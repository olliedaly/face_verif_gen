"""X6 and X7: how each model copes as photos get worse. These need the models, not saved embeddings.

The photos evaluate.py scores on cfg.eval.split are degraded four ways, each at rising severity
(cfg.eval.robustness): Gaussian blur, shrinking and enlarging back, JPEG compression, and a grey
square over part of the face. Severity 0 is the photo as it is. Each degraded set is made once,
with fixed random positions for the squares, and embedded by every run in cfg.compare.runs.

X6  Embedding length: the mean length of each model's embedding before it's scaled to length 1, at
    each severity, as a share of the clean photos' mean. A model whose length tracks how
    recognisable a photo is carries a quality signal (AdaFace builds on this).
X7  Robustness: every pair has one photo as it is and the other degraded, as when a clear enrolment
    photo meets a poor capture. Each pair is counted both ways round. At each severity:
      TAR at the target FAR, with the threshold set at that severity so FAR is the target: how
        well genuine and impostor pairs stay apart;
      TAR and FAR at val's threshold for clean photos: what a deployed system, whose threshold
        doesn't know the photo is degraded, would do.

  uv run python -m face_verif_gen.robustness out_dir=outputs/m6/val
  uv run python -m face_verif_gen.robustness eval.split=test out_dir=outputs/m6/test   # once
"""

import json
import math
from pathlib import Path

import hydra
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms.functional import gaussian_blur

from face_verif_gen import compare, metrics
from face_verif_gen.evaluate import dataset, load_model
from face_verif_gen.fixes import GREY
from face_verif_gen.verify import bin_edges, embed, pick_faces

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  after choosing the backend that needs no display

KINDS = {  # the config key, and how each severity is written
    "blur": "Gaussian blur, sigma {} px",
    "downscale": "shrunk to {} px and back",
    "jpeg": "JPEG quality {}",
    "occlude": "grey square, {} px side",
}


def blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel = 2 * math.ceil(3 * sigma) + 1  # covers 3 standard deviations each side
    blurred = gaussian_blur(images.float(), kernel_size=kernel, sigma=sigma)
    return blurred.round().clamp(0, 255).to(torch.uint8)


def downscale(images: torch.Tensor, side: int) -> torch.Tensor:
    size = images.shape[-1]
    small = F.interpolate(images.float(), size=side, mode="area")
    back = F.interpolate(small, size=size, mode="bilinear", align_corners=False)
    return back.round().clamp(0, 255).to(torch.uint8)


def jpeg(images: torch.Tensor, quality: int) -> torch.Tensor:
    encoded = encode_jpeg(list(images.cpu()), quality=quality)
    return torch.stack(decode_jpeg(encoded)).to(images.device)


def occlude(images: torch.Tensor, side: int, generator: torch.Generator) -> torch.Tensor:
    """A mid-grey square of the given side at a random place in each photo, wholly inside it."""
    n, size = len(images), images.shape[-1]
    top, left = torch.randint(size - side + 1, (2, n), generator=generator)
    p = torch.arange(size)
    rows = (p[None] >= top[:, None]) & (p[None] < top[:, None] + side)
    columns = (p[None] >= left[:, None]) & (p[None] < left[:, None] + side)
    square = (rows[:, :, None] & columns[:, None, :])[:, None].to(images.device)
    return images.masked_fill(square, GREY)


def degrade(images: torch.Tensor, kind: str, level, seed: int) -> torch.Tensor:
    """images at one severity of one kind of degradation; the same every call."""
    if kind == "blur":
        return blur(images, level)
    if kind == "downscale":
        return downscale(images, level)
    if kind == "jpeg":
        return jpeg(images, level)
    if kind == "occlude":
        return occlude(images, level, torch.Generator().manual_seed(seed))
    raise ValueError(f"unknown degradation {kind!r}")


def degrade_in_batches(
    images: torch.Tensor, kind: str, level, seed: int, device: torch.device, batch: int = 1024
) -> torch.Tensor:
    """degrade on the CPU-held images, batch by batch on device, so a large split fits in GPU
    memory; the same output as one call. The squares are drawn in one call over every photo
    instead, on the CPU, as their random positions depend on how many photos are drawn for."""
    if kind == "occlude":
        return degrade(images, kind, level, seed)
    return torch.cat([degrade(b.to(device), kind, level, seed).cpu() for b in images.split(batch)])


@torch.inference_mode()
def cross_histograms(
    clean: torch.Tensor,
    degraded: torch.Tensor,
    labels: torch.Tensor,
    bins: int = 20_000,
    chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Counts of the cosine of every pair (clean photo i, degraded photo j), i != j, in each of
    bins equal bins over [-1, 1]: (genuine, impostor), as verify.pair_histograms."""
    n = len(clean)
    genuine = torch.zeros(bins, dtype=torch.float64, device=clean.device)
    impostor = torch.zeros_like(genuine)
    columns = torch.arange(n, device=clean.device)
    for start in range(0, n, chunk):
        rows = columns[start : start + chunk]
        s = (clean[rows] @ degraded.T).clamp(-1, 1)
        index = ((s + 1) / 2 * bins).long().clamp(max=bins - 1)
        other = columns[None] != rows[:, None]
        same = labels[rows, None] == labels[None]
        genuine += torch.bincount(index[other & same], minlength=bins).double()
        impostor += torch.bincount(index[other & ~same], minlength=bins).double()
    return genuine.cpu().numpy(), impostor.cpu().numpy()


def weights_in(folder: Path) -> Path:
    """A run folder's final weights: train.py's model.pt, else its checkpoint.pt (M4's, from
    before model.pt existed, or a link to an i_use_arc_btw checkpoint)."""
    final = folder / "model.pt"
    return final if final.exists() else folder / "checkpoint.pt"


def severities(cfg: DictConfig) -> list[tuple[str, object]]:
    """(kind, level) for every degraded set, in config order."""
    r = cfg.eval.robustness
    return [(kind, level) for kind in KINDS for level in r[kind]]


def rows(cfg: DictConfig) -> list[tuple[str, str, str]]:
    """Per degradation, the run-level summaries compared across combinations."""
    far = f"{cfg.eval.robustness.far:g}"
    table = []
    for kind in KINDS:
        table.append(
            (f"X7 {kind}: mean TAR", f"{kind}: TAR at FAR {far}, mean over severities", "share")
        )
    for kind in KINDS:
        table.append(
            (f"X6 {kind}: length at worst", f"{kind}: embedding length at worst / clean", "count")
        )
    return table


def run(cfg: DictConfig) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev, r = cfg.eval, cfg.eval.robustness
    split = ev.split
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    edges = bin_edges()

    ds = dataset(cfg, split)
    faces = pick_faces(ds.labels, ev.per_identity, ev.face_seed)  # as evaluate.py scores
    loader = DataLoader(Subset(ds, faces), batch_size=1024, num_workers=ev.num_workers)
    images = torch.cat([batch for batch, _ in loader])
    labels = torch.as_tensor(ds.labels[faces], device=device)

    folders = list(map(Path, cfg.compare.runs))
    models, runs = {}, []
    for folder in folders:
        cfg.eval.weights = str(weights_in(folder))
        models[folder] = load_model(cfg).to(device).eval()
        saved = torch.load(folder / "eval-val" / "embeddings_val.pt", weights_only=True)
        val = json.loads((folder / "eval-val" / "results_val.json").read_text())
        threshold = val[f"as is: threshold at FAR {r.far:g}"]
        runs.append({**saved["run"], "folder": str(folder), "threshold": threshold})

    def embed_all(photos: torch.Tensor, model) -> torch.Tensor:
        return embed(
            model,
            TensorDataset(photos, torch.zeros(len(photos))),
            range(len(photos)),
            device,
            ev.batch_size,
            unit=False,
        )

    clean = {}
    for folder in folders:
        raw = embed_all(images, models[folder])
        clean[folder] = (F.normalize(raw, dim=1), float(raw.norm(dim=1).mean()))
    curves = {
        str(f): {
            "length": {},
            "tar at far": {},
            "tar at val threshold": {},
            "far at val threshold": {},
        }
        for f in folders
    }
    for kind, level in [("clean", 0), *severities(cfg)]:
        if kind == "clean":
            photos = images
        else:
            photos = degrade_in_batches(images, kind, level, r.seed, device)
        for folder, info in zip(folders, runs, strict=True):
            raw = embed_all(photos, models[folder])
            unit = F.normalize(raw, dim=1)
            genuine, impostor = cross_histograms(clean[folder][0], unit, labels)
            tar, _ = metrics.tar_at_far(edges, edges, r.far, genuine, impostor)
            tar_val, far_val = metrics.rates_at_threshold(
                edges, edges, info["threshold"], genuine, impostor
            )
            c, key = curves[str(folder)], f"{kind} {level}"
            c["length"][key] = float(raw.norm(dim=1).mean()) / clean[folder][1]
            c["tar at far"][key] = tar
            c["tar at val threshold"][key] = tar_val
            c["far at val threshold"][key] = far_val
        print(f"{kind} {level}: done", flush=True)

    for info in runs:
        c = curves[info["folder"]]
        info["results"] = {}
        for kind in KINDS:
            keys = [f"{kind} {level}" for level in r[kind]]
            info["results"][f"X7 {kind}: mean TAR"] = float(
                np.mean([c["tar at far"][k] for k in keys])
            )
            info["results"][f"X6 {kind}: length at worst"] = c["length"][keys[-1]]
    markdown, numbers = compare.report(runs, cfg, rows(cfg), f"Robustness on {split}")
    markdown += "\n\n" + severity_tables(runs, curves, cfg)
    (out / f"robustness_{split}.md").write_text(markdown + "\n")
    numbers["curves"] = curves
    (out / f"robustness_{split}.json").write_text(json.dumps(numbers, indent=1))
    draw(runs, curves, cfg, out)
    print(markdown)
    return numbers


def severity_tables(runs: list[dict], curves: dict, cfg: DictConfig) -> str:
    """Per degradation: each combination's mean over seeds at every severity, for TAR at the
    target FAR, TAR and FAR at val's clean threshold, and embedding length."""
    r = cfg.eval.robustness
    groups = compare.combinations(runs)
    measures = [
        ("tar at far", f"TAR at FAR {r.far:g}, threshold set at each severity", "{:.1%}"),
        ("tar at val threshold", "TAR at val's clean threshold", "{:.1%}"),
        ("far at val threshold", "FAR at val's clean threshold", "{:.1e}"),
        ("length", "embedding length / clean", "{:.2f}"),
    ]
    lines = []
    for kind, words in KINDS.items():
        levels = [("clean", 0)] + [(kind, level) for level in r[kind]]
        lines += [f"## {words.format('...')}", ""]
        for measure, title, fmt in measures:
            lines += [f"**{title}**, mean over seeds", ""]
            lines += ["| severity | " + " | ".join(compare.name(c) for c in groups) + " |"]
            lines.append("|---" * (len(groups) + 1) + "|")
            for k, level in levels:
                name = "clean" if k == "clean" else words.format(level)
                cells = []
                for group in groups.values():
                    values = [curves[run["folder"]][measure][f"{k} {level}"] for run in group]
                    cells.append(fmt.format(np.mean(values)))
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


STYLE = {"softmax": "tab:blue", "arcface": "tab:orange", "iresnet18": "-", "dinov2": "--"}


def draw(runs: list[dict], curves: dict, cfg: DictConfig, out: Path) -> None:
    """X7's TAR and X6's embedding length against severity: a panel per degradation, a line per
    run, as PNGs in out."""
    r, split = cfg.eval.robustness, cfg.eval.split
    for measure, ylabel, name in [
        ("tar at far", f"TAR at FAR {r.far:g}", "x7_robustness"),
        ("length", "embedding length / clean", "x6_length"),
    ]:
        fig, axes = plt.subplots(1, len(KINDS), figsize=(16, 4.2), sharey=True)
        for ax, (kind, words) in zip(axes, KINDS.items(), strict=True):
            levels = [0, *r[kind]]
            keys = ["clean 0"] + [f"{kind} {level}" for level in r[kind]]
            seen = set()
            for run in runs:
                combination = (run["model"], run["head"])
                label = compare.name(combination) if combination not in seen else None
                seen.add(combination)
                ys = [curves[run["folder"]][measure][k] for k in keys]
                ax.plot(
                    range(len(levels)),
                    ys,
                    marker="o",
                    ms=3,
                    lw=1.2,
                    label=label,
                    color=STYLE[run["head"]],
                    linestyle=STYLE[run["model"]],
                )
            ax.set_xticks(range(len(levels)), ["clean", *map(str, r[kind])])
            ax.set_xlabel(words.format("..."))
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{ylabel} as one photo of each pair is degraded, on {split}, every seed")
        fig.tight_layout()
        fig.savefig(out / f"{name}_{split}.png", dpi=150)
        plt.close(fig)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
