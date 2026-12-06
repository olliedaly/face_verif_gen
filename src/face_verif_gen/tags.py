"""Tag every photo of a split with what might make it hard to match: head pose, sharpness and
brightness.

M7 slices pairs by these tags, such as how far apart the two photos' heads are turned, to find
where the model fails most. The tags don't depend on the model being studied, so they're made
once for every run. The fourth tag, the unsure score, does depend on it: it's each photo's cosine
with that run's unsure direction, taken from the run's saved embeddings.

- yaw, pitch, roll: degrees, from 6DRepNet (pose.py). Yaw is the head turned left or right.
- sharpness: the variance of the Laplacian of the face's grey levels. The Laplacian responds to
  edges, so a blurred face scores low.
- brightness: the mean grey level of the face, 0 to 255.

Sharpness and brightness are measured in FACE_BOX, where the alignment puts eyes, nose and mouth,
so the background doesn't count.

Writes cfg.gap.tags: one row per photo, with its path, as in the manifest.

  uv run python -m face_verif_gen.tags out_dir=outputs/m7   (out_dir: where Hydra's log goes)
"""

from pathlib import Path

import hydra
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.hub import download_url_to_file
from torch.utils.data import DataLoader

from face_verif_gen.data import FaceDataset
from face_verif_gen.pose import SixDRepNet, head_pose, load_sixdrepnet

# Rows 36 to 99 and columns 28 to 83 of a 112 x 112 photo. The alignment template puts the eyes
# at row 52, columns 38 and 74, and the mouth's corners at row 92.
FACE_BOX = (slice(36, 100), slice(28, 84))
LUMA = (0.299, 0.587, 0.114)  # how bright red, green and blue look (ITU-R BT.601)
LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


def grey(images: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) uint8 RGB -> (B, 1, H, W) float grey levels, 0 to 255."""
    weights = torch.tensor(LUMA, device=images.device)[None, :, None, None]
    return (images.float() * weights).sum(1, keepdim=True)


def brightness(images: torch.Tensor) -> torch.Tensor:
    """(B,) the mean grey level in FACE_BOX."""
    rows, columns = FACE_BOX
    return grey(images)[:, :, rows, columns].mean((1, 2, 3))


def sharpness(images: torch.Tensor) -> torch.Tensor:
    """(B,) the variance of the Laplacian over FACE_BOX."""
    rows, columns = FACE_BOX
    # One pixel more on each side, so the 3 x 3 filter gives a value for every pixel in the box.
    around = grey(images)[
        :, :, rows.start - 1 : rows.stop + 1, columns.start - 1 : columns.stop + 1
    ]
    laplacian = F.conv2d(around, LAPLACIAN.to(images.device)[None, None])
    return laplacian.var((1, 2, 3), correction=0)


@torch.inference_mode()
def tag_photos(
    dataset: FaceDataset,
    pose_model: SixDRepNet,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 0,
) -> pd.DataFrame:
    """One row per photo of dataset, in its order: path, label, yaw, pitch, roll, sharpness and
    brightness. pose_model must be on device."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    batches = []
    for images, _ in loader:
        images = images.to(device)
        pitch, yaw, roll = head_pose(pose_model, images).T
        batches.append(
            torch.stack([yaw, pitch, roll, sharpness(images), brightness(images)], 1).cpu()
        )
    values = torch.cat(batches).numpy()
    tags = pd.DataFrame(values, columns=["yaw", "pitch", "roll", "sharpness", "brightness"])
    tags.insert(0, "path", dataset.paths)
    tags.insert(1, "label", dataset.labels)
    return tags


def pose_weights(cfg: DictConfig) -> Path:
    """6DRepNet's weights, downloaded on first use and refused if their sha256 differs."""
    path = Path(cfg.gap.pose_weights)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # hash_prefix checks the sha256 starts with this; the whole hash is given, so it must match.
        download_url_to_file(cfg.gap.pose_url, str(path), hash_prefix=cfg.gap.pose_sha256)
    return path


def run(cfg: DictConfig) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, g = cfg.data, cfg.gap
    dataset = FaceDataset(d.manifest, d.root, d.split_file, g.split, array=d.array)
    pose_model = load_sixdrepnet(pose_weights(cfg)).to(device)
    tags = tag_photos(dataset, pose_model, device, g.batch_size, g.num_workers)
    out = Path(g.tags)
    out.parent.mkdir(parents=True, exist_ok=True)
    tags.to_parquet(out, index=False)
    print(f"wrote {out}: {len(tags):,} photos of {tags['label'].nunique():,} people")
    print(tags.describe().loc[["mean", "min", "25%", "50%", "75%", "max"]].round(1).to_string())
    return tags


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
