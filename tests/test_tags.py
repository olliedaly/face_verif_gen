"""tags.py's sharpness and brightness on photos whose answer is known, and a tagging run on a tiny
fake dataset."""

import pytest
import torch
from torchvision.transforms.functional import gaussian_blur

from face_verif_gen import tags
from face_verif_gen.pose import SixDRepNet, head_pose
from face_verif_gen.tags import FACE_BOX, brightness, grey, sharpness


@pytest.fixture
def faces():
    torch.manual_seed(0)
    return torch.randint(0, 256, (4, 3, 112, 112), dtype=torch.uint8)


def outside_box_changed(images: torch.Tensor, value: int) -> torch.Tensor:
    """The photos with every pixel outside FACE_BOX, and one pixel beyond it, set to value."""
    rows, columns = FACE_BOX
    changed = torch.full_like(images, value)
    inner = (slice(rows.start - 1, rows.stop + 1), slice(columns.start - 1, columns.stop + 1))
    changed[:, :, inner[0], inner[1]] = images[:, :, inner[0], inner[1]]
    return changed


def test_a_flat_photo_has_its_grey_level_as_brightness_and_no_sharpness():
    flat = torch.full((2, 3, 112, 112), 90, dtype=torch.uint8)
    torch.testing.assert_close(brightness(flat), torch.full((2,), 90.0))
    torch.testing.assert_close(sharpness(flat), torch.zeros(2))


def test_a_smooth_ramp_has_no_sharpness():
    """Brightness rising steadily across the face has no edges, so the Laplacian is 0 there. A
    filter that doesn't sum to 0 would also measure the brightness itself."""
    ramp = (torch.arange(112) * 2).to(torch.uint8).expand(1, 3, 112, 112)
    torch.testing.assert_close(sharpness(ramp), torch.zeros(1))


def test_green_looks_brighter_than_blue():
    photos = torch.zeros(2, 3, 8, 8, dtype=torch.uint8)
    photos[0, 1], photos[1, 2] = 255, 255  # photo 0 pure green, photo 1 pure blue
    levels = grey(photos)[:, 0, 0, 0]
    torch.testing.assert_close(levels, torch.tensor([0.587 * 255, 0.114 * 255]))


def test_the_background_changes_neither_tag(faces):
    for value in (0, 255):
        background = outside_box_changed(faces, value)
        torch.testing.assert_close(brightness(background), brightness(faces))
        torch.testing.assert_close(sharpness(background), sharpness(faces))


def test_more_blur_means_less_sharpness(faces):
    blurred = [gaussian_blur(faces, kernel_size=31, sigma=s) for s in (0.5, 1.0, 2.0, 4.0)]
    scores = torch.stack([sharpness(faces)] + [sharpness(b) for b in blurred])  # (5, 4)
    assert (scores.diff(dim=0) < 0).all()


def test_tagging_gives_one_row_per_photo_in_the_datasets_order(faces):
    class Photos(torch.utils.data.Dataset):
        paths = [f"000{i}/{i}.png" for i in range(len(faces))]
        labels = [0, 0, 1, 1]

        def __len__(self):
            return len(faces)

        def __getitem__(self, i):
            return faces[i], self.labels[i]

    torch.manual_seed(0)
    model = SixDRepNet().eval()
    result = tags.tag_photos(Photos(), model, torch.device("cpu"), batch_size=3)
    assert list(result.columns) == [
        "path",
        "label",
        "yaw",
        "pitch",
        "roll",
        "sharpness",
        "brightness",
    ]
    assert result["path"].tolist() == Photos.paths
    assert result["label"].tolist() == Photos.labels
    # Batches of 3 and 1: each row's tags must be its own photo's, wherever a batch ended.
    expected = torch.cat([head_pose(model, faces)[:, [1, 0, 2]], sharpness(faces)[:, None]], 1)
    expected = torch.cat([expected, brightness(faces)[:, None]], 1)
    columns = ["yaw", "pitch", "roll", "sharpness", "brightness"]
    torch.testing.assert_close(torch.tensor(result[columns].to_numpy()), expected)
