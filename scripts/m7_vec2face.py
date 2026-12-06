"""Generate M7's candidate photos with Vec2Face+ (Wu et al., 2025), from each training person's
reference photos. Runs in Vec2Face+'s own environment, from its repo:

  cd ~/Work/vec2face_plus && .venv/bin/python <repo>/scripts/m7_vec2face.py <repo>/data/m7

Reads <dir>/references_images.npy and references_labels.npy (m7_data.py gap.step=references).
Writes <dir>/candidates_images.npy, uint8 (N, 3, 112, 112), and <dir>/candidates.parquet: each
candidate's label, arm, pose and identity, the cosine between the generated photo and its
reference by Vec2Face+'s face model. m7_data.py gap.step=select checks and chooses among them.

Two rounds over every reference photo. Each round makes one turned candidate and one at an
ordinary angle per reference, cycling through the poses, so a person's first candidates come from
different reference photos.

Pose is given to Vec2Face+ as a drawing of five landmarks on black: the eyes in red, the nose tip
in green, the mouth's corners in blue, as in the repo's landmarks/images. A pose's landmarks lie
a fraction of the way from ArcFace's front-facing template to the repo's profile example, or its
mirror image.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())  # Vec2Face+'s repo

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pixel_generator.vec2face.model_vec2face as model_vec2face  # noqa: E402
import torch  # noqa: E402
from models import iresnet  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pixel_generator.vec2face.pose_condition import PoseCondModel  # noqa: E402

FRONT = np.array([[38.29, 51.70], [73.53, 51.50], [56.03, 71.74], [41.55, 92.37], [70.73, 92.20]])
PROFILE = np.array([[50.5, 48.6], [55.7, 48.6], [38.8, 64.8], [52.0, 82.4], [57.0, 82.4]])
MIRROR = PROFILE * [-1, 1] + [112, 0]
COLOURS = [(255, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 255)]
TURNED = {f"{side} {t:.2f}": t for t in (0.67, 0.83, 1.0) for side in ("left", "right")}
ORDINARY = {"front 0.00": 0.0, "left 0.33": 1 / 3, "right 0.33": 1 / 3}
BATCH = 256


def landmarks(pose: str, t: float) -> np.ndarray:
    profile = MIRROR if pose.startswith("right") else PROFILE
    return FRONT + t * (profile - FRONT)


def drawing(points: np.ndarray) -> torch.Tensor:
    """(3, 112, 112) in [-1, 1], as the repo's loader gives its landmark images."""
    image = Image.new("RGB", (112, 112))
    draw = ImageDraw.Draw(image)
    for (x, y), colour in zip(points, COLOURS, strict=True):
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=colour)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1


def to_unit(images: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(images)).to(device).float() / 127.5 - 1


def main(folder: Path) -> None:
    torch.manual_seed(0)
    np.random.seed(0)  # Vec2Face+ draws its masking ratio from NumPy's global generator
    device = torch.device("cuda")
    vec2face = model_vec2face.vec2face_vit_base_patch16(
        mask_ratio_mu=0.85,
        mask_ratio_std=0.05,
        mask_ratio_min=0.8,
        mask_ratio_max=0.9,
        use_rep=True,
        rep_dim=512,
        rep_drop_prob=0.0,
        use_class_label=False,
        use_lora=True,
        lora_r=8,
        lora_alpha=32,
        lora_drop=0.0,
    )
    pose_model = PoseCondModel()
    weights = torch.load("vec2face_plus/pose_model.pth", map_location="cpu")
    vec2face.load_state_dict(weights["model_vec2face"])
    pose_model.load_state_dict(weights["pose_model"])
    face_model = iresnet("100")
    face_model.load_state_dict(torch.load("weights/arcface-r100-glint360k.pth", map_location="cpu"))
    vec2face, pose_model, face_model = (
        m.to(device).eval() for m in (vec2face, pose_model, face_model)
    )

    refs = np.load(folder / "references_images.npy", mmap_mode="r")
    ref_labels = np.load(folder / "references_labels.npy")
    turned, ordinary = list(TURNED), list(ORDINARY)
    names = turned + ordinary
    poses = {**TURNED, **ORDINARY}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        cond = pose_model(torch.stack([drawing(landmarks(n, poses[n])) for n in names]).to(device))
    cond = cond.float()

    n = len(refs)
    out = np.lib.format.open_memmap(
        folder / "candidates_images.npy", mode="w+", dtype=np.uint8, shape=(4 * n, 3, 112, 112)
    )
    rows, written = [], 0
    for round_ in range(2):
        for start in range(0, n, BATCH):
            index = np.arange(start, min(start + BATCH, n))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                features = face_model(to_unit(refs[index], device)).float()
                for arm, choices, offset in (
                    ("turned-generated", turned, 3 * round_),
                    ("ordinary-generated", ordinary, round_),
                ):
                    pose = [choices[(i + offset) % len(choices)] for i in index]
                    c = cond[[names.index(p) for p in pose]]
                    _, _, images, *_ = vec2face(features, c)
                    images = images.float().clamp(-1, 1)
                    identity = torch.nn.functional.cosine_similarity(
                        face_model(images).float(), features
                    )
                    pixels = ((images + 1) * 127.5).round().to(torch.uint8).cpu().numpy()
                    out[written : written + len(index)] = pixels
                    written += len(index)
                    rows += [
                        {"label": int(ref_labels[i]), "arm": arm, "pose": p, "identity": float(s)}
                        for i, p, s in zip(index, pose, identity.cpu().tolist(), strict=True)
                    ]
            print(f"round {round_ + 1}: {index[-1] + 1:,} of {n:,} references", flush=True)
    out.flush()
    pd.DataFrame(rows).to_parquet(folder / "candidates.parquet", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
