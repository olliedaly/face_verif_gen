"""The photos M7 adds to training, one set per arm, each as <stem>_images.npy and <stem>_labels.npy
for data.extra. Every arm adds the same number of photos of each person.

- turned-real: real training photos with the head turned at least turned_min_yaw, repeated.
- turned-generated: Vec2Face+ photos of each training person with the head turned.
- ordinary-generated: Vec2Face+ photos of the same people at the angles most real photos have,
  from the same reference photos: what generated photos add when they aren't turned.

Steps, in order (the second runs in Vec2Face+'s own environment):
  uv run python -m face_verif_gen.m7_data gap.step=references
  (cd ~/Work/vec2face_plus && .venv/bin/python <repo>/scripts/m7_vec2face.py <repo>/data/m7)
  uv run python -m face_verif_gen.m7_data gap.step=select
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from face_verif_gen.data import FaceDataset
from face_verif_gen.pose import head_pose, load_sixdrepnet

ARMS = ("turned-real", "turned-generated", "ordinary-generated")


def references(tags: pd.DataFrame, per_person: int) -> np.ndarray:
    """Each person's per_person photos with the smallest turn, or all of theirs if fewer: row
    numbers of tags, person by person."""
    order = tags.assign(turn=tags["yaw"].abs()).sort_values(["label", "turn"], kind="stable")
    return order.groupby("label").head(per_person).index.to_numpy()


def per_person_counts(candidates: pd.DataFrame, g: DictConfig) -> pd.Series:
    """How many photos each arm adds per person: what both generated arms can give after their
    checks, at most g.per_person. candidates: label, arm, yaw, identity (cosine to reference)."""
    passing = keep(candidates, g)
    counts = passing.groupby(["label", "arm"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(ARMS[1:]), fill_value=0)
    return counts.min(axis=1).clip(upper=g.per_person)


def keep(candidates: pd.DataFrame, g: DictConfig) -> pd.DataFrame:
    """The candidates that pass their arm's checks: still the reference's person to the
    generator's face model, and turned (or not) as the arm asks."""
    turn = candidates["yaw"].abs()
    turned = (candidates["arm"] == "turned-generated") & (turn >= g.min_turn)
    ordinary = (candidates["arm"] == "ordinary-generated") & (turn < g.max_ordinary)
    return candidates[(turned | ordinary) & (candidates["identity"] >= g.min_identity)]


def choose_generated(candidates: pd.DataFrame, counts: pd.Series, g: DictConfig) -> pd.DataFrame:
    """counts[label] passing candidates of each person in each generated arm, in candidate
    order, which cycles through the person's reference photos."""
    passing = keep(candidates, g)
    rank = passing.groupby(["label", "arm"]).cumcount()
    return passing[rank < passing["label"].map(counts).fillna(0).to_numpy()]


def choose_real_turned(tags: pd.DataFrame, counts: pd.Series, g: DictConfig) -> np.ndarray:
    """counts[label] real photos of each person turned at least g.turned_min_yaw, drawn with
    repeats. A person with none gets none; the photos they'd have had are drawn from everyone's
    turned photos, so the arm adds as many photos in all as the others."""
    rng = np.random.default_rng(g.seed)
    turned = tags.index[tags["yaw"].abs() >= g.turned_min_yaw]
    by_person = pd.Series(turned, index=tags.loc[turned, "label"]).groupby(level=0)
    rows, missing = [], 0
    for label, n in counts.items():
        if n == 0:
            continue
        if label in by_person.groups:
            rows.append(rng.choice(by_person.get_group(label).to_numpy(), n, replace=True))
        else:
            missing += n
    rows.append(rng.choice(turned.to_numpy(), missing, replace=True))
    return np.concatenate(rows)


def write_set(stem: Path, images: np.ndarray, labels: np.ndarray) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{stem}_images.npy", images)
    np.save(f"{stem}_labels.npy", np.asarray(labels, dtype=np.int64))


def training_images(cfg: DictConfig, rows: np.ndarray) -> np.ndarray:
    d = cfg.data
    train = FaceDataset(d.manifest, d.root, d.split_file, "train", array=d.array)
    return np.stack([train[int(r)][0].numpy() for r in rows])


@torch.inference_mode()
def yaws(images: np.ndarray, weights: str, device: torch.device, chunk: int = 256) -> np.ndarray:
    """Each photo's yaw, read chunk by chunk so a memory-mapped array is never loaded whole."""
    model = load_sixdrepnet(weights).to(device)
    found = []
    for start in range(0, len(images), chunk):
        batch = torch.from_numpy(np.asarray(images[start : start + chunk])).to(device)
        found.append(head_pose(model, batch)[:, 1].cpu())
    return torch.cat(found).numpy()


def run(cfg: DictConfig) -> None:
    g, out = cfg.gap, Path(cfg.gap.m7_data)
    tags = pd.read_parquet(g.train_tags)
    if g.step == "references":
        rows = references(tags, g.per_person)
        write_set(out / "references", training_images(cfg, rows), tags.loc[rows, "label"])
        print(f"{len(rows):,} reference photos of {tags.loc[rows, 'label'].nunique():,} people")
        return
    if g.step != "select":
        raise SystemExit(f"gap.step must be references or select, not {g.step!r}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = np.load(out / "candidates_images.npy", mmap_mode="r")
    candidates = pd.read_parquet(out / "candidates.parquet")
    candidates["yaw"] = yaws(images, g.pose_weights, device)
    candidates.to_parquet(out / "candidates.parquet", index=False)
    counts = per_person_counts(candidates, g)
    chosen = choose_generated(candidates, counts, g)
    for arm in ARMS[1:]:
        mine = chosen[chosen["arm"] == arm]
        write_set(out / arm, np.asarray(images[mine.index.to_numpy()]), mine["label"])
    real = choose_real_turned(tags, counts, g)
    write_set(out / "turned-real", training_images(cfg, real), tags.loc[real, "label"])
    print(f"{int(counts.sum()):,} photos per arm, {(counts == 0).sum()} people get none")
    print(chosen.groupby("arm")["yaw"].apply(lambda y: y.abs().describe()).unstack().round(1))


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
