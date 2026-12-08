"""pose.py's 6DRepNet against the authors' own code, and its yaw against CFP-FP's known poses.

Why: the yaw tag decides which pairs M7 calls cross-pose. A wrong group count, a swapped matrix
column or a wrong axis would still give angles, just meaningless ones. Matching the authors' code
with the same weights checks the network and the maths; CFP-FP, whose pairs are a frontal and a
profile photo of one person, checks that the angles mean what they say on 112 x 112 aligned crops,
which aren't what 6DRepNet was trained on.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from reference import sixdrepnet_net as theirs
from torchvision import transforms

from face_verif_gen.benchmarks import load_bin
from face_verif_gen.pose import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SixDRepNet,
    angles,
    head_pose,
    load_sixdrepnet,
    pose_input,
    rotation_from_6d,
)

ROOT = Path(__file__).parents[1]
WEIGHTS = ROOT / "checkpoints" / "6DRepNet_300W_LP_AFLW2000.pth"
CFP_FP = ROOT / "data" / "benchmarks" / "cfp_fp.bin"


def their_model() -> torch.nn.Module:
    return theirs.SixDRepNet("RepVGG-B1g2", "", deploy=True, pretrained=False).eval()


def their_angles(rotation: torch.Tensor) -> torch.Tensor:
    return theirs.compute_euler_angles_from_rotation_matrices(rotation) * 180 / math.pi


def test_same_weights_give_the_same_rotations_as_the_authors_code():
    """With random weights, so it runs without the checkpoint, in CI."""
    torch.manual_seed(0)
    reference = their_model()
    ours = SixDRepNet().eval()
    ours.load_state_dict(reference.state_dict())  # strict: every name and shape must match
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(ours(x), reference(x))


def test_rotations_and_angles_match_the_authors_maths():
    torch.manual_seed(0)
    six = torch.randn(64, 6)
    rotation = rotation_from_6d(six)
    torch.testing.assert_close(rotation, theirs.compute_rotation_matrix_from_ortho6d(six))
    # A rotation: its columns are unit length and at right angles, and it doesn't mirror.
    eye = torch.eye(3).expand(64, 3, 3)
    torch.testing.assert_close(rotation.transpose(1, 2) @ rotation, eye, atol=1e-5, rtol=0)
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(64), atol=1e-5, rtol=0)
    torch.testing.assert_close(angles(rotation), their_angles(rotation), atol=1e-4, rtol=0)


def test_a_turn_about_the_vertical_axis_reads_as_yaw_alone():
    turn = math.radians(30)
    c, s = math.cos(turn), math.sin(turn)
    about_vertical = torch.tensor([[[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]])
    pitch, yaw, roll = angles(about_vertical)[0].tolist()
    assert yaw == pytest.approx(30, abs=1e-4)
    assert pitch == pytest.approx(0, abs=1e-4) and roll == pytest.approx(0, abs=1e-4)


def test_input_matches_the_authors_transforms_to_one_grey_level():
    """Theirs resizes with Pillow, which rounds each enlarged pixel to a whole grey level."""
    torch.manual_seed(0)
    images = torch.randint(0, 256, (4, 3, 112, 112), dtype=torch.uint8)
    their_transforms = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    expected = torch.stack(
        [their_transforms(Image.fromarray(im.permute(1, 2, 0).numpy())) for im in images]
    )
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    grey_levels = (pose_input(images) - expected) * std * 255
    assert grey_levels.abs().max() <= 1 + 1e-3


def test_float_input_is_refused():
    with pytest.raises(TypeError):
        pose_input(torch.zeros(1, 3, 112, 112))


@pytest.mark.skipif(not WEIGHTS.exists(), reason="needs 6DRepNet's weights in checkpoints/")
def test_released_weights_load_into_both_and_agree():
    reference = their_model()
    reference.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    torch.manual_seed(0)
    images = torch.randint(0, 256, (2, 3, 112, 112), dtype=torch.uint8)
    with torch.no_grad():
        expected = their_angles(reference(pose_input(images)))
    torch.testing.assert_close(head_pose(load_sixdrepnet(WEIGHTS), images), expected)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (WEIGHTS.exists() and CFP_FP.exists()), reason="needs 6DRepNet's weights and CFP-FP"
)
def test_cfp_fps_profile_photos_read_as_turned_and_frontal_ones_as_not():
    """CFP-FP's pairs are a frontal photo then a profile one. 6DRepNet reads true profiles,
    about 90 degrees, at about 60 on these crops, but it ranks every pair the right way."""
    images, _ = load_bin(CFP_FP)
    images = images[:2000]  # the first 1,000 pairs
    model = load_sixdrepnet(WEIGHTS).cuda()
    yaw = torch.cat([head_pose(model, b.cuda())[:, 1].cpu() for b in images.split(500)]).abs()
    frontal, profile = yaw[0::2], yaw[1::2]
    assert frontal.median() < 5
    assert profile.median() > 50
    assert (profile > frontal + 20).float().mean() > 0.99
    assert np.isfinite(yaw.numpy()).all()
