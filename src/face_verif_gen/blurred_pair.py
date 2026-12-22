"""IResNet-18 on two pairs of NASA portraits, at the threshold for FAR 1e-5: one person in two
clear photos, and two people with both photos blurred. Each pair is scored as trained and with
cohort normalisation.

CASIA-WebFace's faces can't be published, so these portraits show on faces that can how a model
trained with ArcFace loss scores two blurred photos of different people above two clear photos of
one person. To measure how often blurred photos of different people are accepted, every val photo
is blurred by the same amount and all their different-person pairs are scored.

Every IResNet-18 run in configs/compare/m5.yaml is scored, each at its own val threshold, which is
set on photos that aren't blurred.

Writes to out_dir: blurred_pair.json, blurred_pair.md, and blurred_pair.jpg (one ArcFace run).

  uv run python -m face_verif_gen.blurred_pair out_dir=outputs/readme
"""

import json
from pathlib import Path

import hydra
import matplotlib
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import DataLoader, Subset, TensorDataset

from face_verif_gen import metrics
from face_verif_gen.evaluate import dataset, load_model
from face_verif_gen.fixes import COHORT_RANGE, cohort_normalisation, cohort_stats
from face_verif_gen.model import preprocess
from face_verif_gen.nasa_photos import DIFFERENT, SAME, download, pair_scores
from face_verif_gen.pipeline import align, alignment_template, detect, detector
from face_verif_gen.readme_figures import INK, QUIET, STYLE, heading
from face_verif_gen.robustness import blur, weights_in
from face_verif_gen.verify import bin_edges, cosine, embed, pair_histograms, pick_faces

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  after choosing the backend that needs no display

PORTRAITS = {  # the figure's name for each, and its Wikimedia Commons file name
    "Sally Ride, 1979": "Sally Ride 1979.jpg",
    "Sally Ride, 1984": "Sally Ride (1984).jpg",
    "Judith Resnik, 1978": "Judith A. Resnik, official portrait.jpg",
}
SAME_PAIR, DIFFERENT_PAIR = (0, 1), (0, 2)  # positions in PORTRAITS
SIGMA = 4  # pixels: the figure's blur, a Gaussian's standard deviation on the 112 x 112 face
FAR = "1e-05"
FIXES = {"as is": "As trained", "cohort normalisation": "With cohort normalisation"}


def verdict(score: float, threshold: float, same: bool) -> tuple[str, str, bool]:
    """Where the score lies, the answer it gives, and whether that answer is right."""
    accepted = score >= threshold
    return (
        "above" if accepted else "below",
        "accepted" if accepted else "rejected",
        accepted == same,
    )


def blurred_val(cfg: DictConfig, device: torch.device) -> TensorDataset:
    """The val photos evaluate.py scores, each blurred by SIGMA, with their labels."""
    ds = dataset(cfg, "val")
    faces = pick_faces(ds.labels, cfg.eval.per_identity, cfg.eval.face_seed)
    loader = DataLoader(
        Subset(ds, faces), batch_size=cfg.eval.batch_size, num_workers=cfg.eval.num_workers
    )
    images = torch.cat([blur(batch.to(device), SIGMA).cpu() for batch, _ in loader])
    return TensorDataset(images, torch.as_tensor(ds.labels[faces]))


def accepted_share(
    emb: torch.Tensor,
    labels: torch.Tensor,
    cohort: torch.Tensor,
    fix: str,
    threshold: float,
    k: int,
) -> float:
    """The share of different-person pairs scoring at or above threshold."""
    score, (lo, hi) = cosine, (-1.0, 1.0)
    if fix != "as is":
        score, (lo, hi) = cohort_normalisation(*cohort_stats(emb, cohort, k)), COHORT_RANGE
    e = bin_edges(lo, hi)
    counts = pair_histograms(emb, labels, score, None, lo, hi)
    return metrics.rates_at_threshold(e, e, threshold, *counts)[1]


def score_run(
    folder: Path, faces: torch.Tensor, val: TensorDataset, cfg: DictConfig, device: torch.device
) -> dict:
    """One run's scores for both pairs of portraits, the different-person pair at every blur, and
    the share of blurred val's different-person pairs it accepts."""
    saved = torch.load(
        folder / "eval-val" / "embeddings_val.pt", weights_only=True, map_location=device
    )
    results = json.loads((folder / "eval-val" / "results_val.json").read_text())
    cfg.eval.weights = str(weights_in(folder))
    model = load_model(cfg).to(device).eval()
    cohort, k = saved["cohort"], cfg.eval.cohort_k
    val_emb = embed(model, val, range(len(val)), device, cfg.eval.batch_size)
    val_labels = val.tensors[1].to(device)
    found = {"run": str(folder), **{key: saved["run"][key] for key in ("head", "seed")}}
    for fix in FIXES:
        threshold = results[f"{fix}: threshold at FAR {FAR}"]
        blurred = {}
        for sigma in (0, *cfg.eval.robustness.blur):
            photos = blur(faces, sigma) if sigma else faces
            with torch.inference_mode():
                emb = F.normalize(model(preprocess(photos.to(device))).float(), dim=1)
            scores = pair_scores(emb, cohort, fix, k)
            if sigma == 0:
                clear = float(scores[SAME_PAIR])
            blurred[str(sigma)] = float(scores[DIFFERENT_PAIR])
        found[fix] = {
            "threshold": threshold,
            "same person, clear": clear,
            "different people, by blur": blurred,
            "blurred val, share accepted": accepted_share(
                val_emb, val_labels, cohort, fix, threshold, k
            ),
        }
    return found


def report(runs: list[dict]) -> str:
    """Every run's scores and thresholds, with accepted pairs in bold, then blurred val's shares."""
    sigmas = list(runs[0]["as is"]["different people, by blur"])
    lines = [
        "# Two pairs of NASA portraits",
        "",
        f"Threshold for FAR {FAR}, set on val. Accepted pairs are in bold. Blur is a Gaussian's",
        "standard deviation in pixels, and both photos of the different-person pair have it.",
        "",
        "| Loss, seed | Scoring | Threshold | Ride 1979 and 1984, clear | "
        + " | ".join(f"Ride and Resnik, blur {s}" for s in sigmas)
        + " |",
        "|---" * (4 + len(sigmas)) + "|",
    ]
    for run in runs:
        for fix, name in FIXES.items():
            r = run[fix]
            scores = [r["same person, clear"], *r["different people, by blur"].values()]
            cells = [f"**{s:.2f}**" if s >= r["threshold"] else f"{s:.2f}" for s in scores]
            lines.append(
                f"| {run['head']}, {run['seed']} | {name} | {r['threshold']:.2f} | "
                + " | ".join(cells)
                + " |"
            )
    lines += [
        "",
        f"# Val with every photo blurred, standard deviation {SIGMA} pixels",
        "",
        f"Share of different-person pairs accepted at the same threshold, whose target is {FAR}.",
        "",
        "| Loss, seed | " + " | ".join(FIXES.values()) + " |",
        "|---|---|---|",
    ]
    for run in runs:
        shares = (f"{run[fix]['blurred val, share accepted']:.3%}" for fix in FIXES)
        lines.append(f"| {run['head']}, {run['seed']} | " + " | ".join(shares) + " |")
    return "\n".join(lines) + "\n"


def draw(faces: torch.Tensor, run: dict, out: Path) -> None:
    """Both pairs, and under each pair one run's score, threshold and answer for each scoring."""
    width, height = 10.0, 4.5  # inches, as are all positions below, from the top left
    fig = plt.figure(figsize=(width, height))

    def write(x: float, y: float, text: str, **style) -> None:
        fig.text(x / width, 1 - y / height, text, **{"color": INK, "fontsize": 11} | style)

    heading(fig, "Are the two photos accepted as the same person?")
    rows = {"as is": (3.32, "cosine", 2), "cohort normalisation": (3.96, "score", 1)}
    for fix, (y, *_) in rows.items():
        write(0.1, y, FIXES[fix].replace("With cohort ", "With cohort\n"), va="top")
    names, blurry = list(PORTRAITS), blur(faces, SIGMA)
    for left, title, pair, photos, same in (
        (1.7, "Same person, clear photos", SAME_PAIR, faces, True),
        (5.95, "Different people, both photos blurred", DIFFERENT_PAIR, blurry, False),
    ):
        write(left, 0.7, title, fontweight="bold")
        for n, k in enumerate(pair):
            x = left + 2.0 * n
            ax = fig.add_axes([x / width, 1 - 2.75 / height, 1.92 / width, 1.92 / height])
            ax.imshow(photos[k].permute(1, 2, 0).numpy(), interpolation="lanczos")
            ax.axis("off")
            write(x, 2.97, names[k], color=QUIET)
        for fix, (y, measure, places) in rows.items():
            r = run[fix]
            score = r["same person, clear"] if same else r["different people, by blur"][str(SIGMA)]
            side, answer, right = verdict(score, r["threshold"], same)
            line = (
                f"{measure} {score:.{places}f}, {side} the threshold of {r['threshold']:.{places}f}"
            )
            write(left, y, line, va="top")
            write(
                left,
                y + 0.22,
                f"{answer} ({'correct' if right else 'wrong'})",
                va="top",
                color=SAME if right else DIFFERENT,
                fontweight="bold",
            )
    fig.savefig(out / "blurred_pair.jpg", dpi=180, pil_kwargs={"quality": 90})
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    session = ort.InferenceSession(str(detector(cfg.pipeline)), providers=["CPUExecutionProvider"])
    template = alignment_template(cfg)
    faces = []
    for name in PORTRAITS.values():
        image = Image.open(download(name, Path("data/nasa"))).convert("RGB")
        _, points = detect(session, image)
        faces.append(np.asarray(align(image, points, template)))
    faces = torch.from_numpy(np.stack(faces)).permute(0, 3, 1, 2)
    val = blurred_val(cfg, device)
    folders = [f for f in map(Path, cfg.compare.runs) if "dinov2" not in f.name]
    runs = [score_run(folder, faces, val, cfg, device) for folder in folders]
    (out / "blurred_pair.json").write_text(json.dumps({"sigma": SIGMA, "runs": runs}, indent=1))
    markdown = report(runs)
    (out / "blurred_pair.md").write_text(markdown)
    print(markdown)
    plt.rcParams.update(STYLE)
    draw(faces, runs[0], out)


if __name__ == "__main__":
    main()
