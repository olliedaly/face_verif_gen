"""The README's figures, drawn from saved results: no model is run and no number is new.

strict_thresholds.png  TAR at every FAR on test for IResNet-18: softmax loss, ArcFace loss, and
                       ArcFace loss with cohort normalisation. One line per seed.
unreadable_pairs.png   the cosines of three kinds of test pair, for seed 0 of IResNet-18 with each
                       loss: same person, different people, and different people with both photos
                       flagged by the unsure rule.
unreadable_pairs_normalised.png  the same pairs' scores after cohort normalisation.
turned_heads.png       M7 on test: FNMR by head turn difference, without and with generated turned
                       heads added to training, and the change at 40 degrees or more from each way
                       of adding photos (arms.py's arms_test.json).

  uv run python -m face_verif_gen.readme_figures out_dir=outputs/readme
  cp outputs/readme/*.png docs/img/
"""

import json
from pathlib import Path

import hydra
import matplotlib
import numpy as np
import torch
from matplotlib.ticker import FuncFormatter, PercentFormatter
from omegaconf import DictConfig

from face_verif_gen import metrics
from face_verif_gen.extras import FAR_GRID, curve
from face_verif_gen.fixes import (
    COHORT_RANGE,
    cohort_normalisation,
    cohort_stats,
    unsure_cutoff,
    unsure_direction,
)
from face_verif_gen.verify import bin_edges, cosine, pair_histograms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  after choosing the backend that needs no display

INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SOFTMAX, ARCFACE, FIXED = "#257de0", "#f47230", "#00b894"
SAME, DIFFERENT, UNREADABLE = "#6a4ce2", "#8a8a8a", "#ec4647"
STYLE = {
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": QUIET,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.axisbelow": True,
    "xtick.color": QUIET,
    "ytick.color": QUIET,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "figure.dpi": 100,
    "savefig.dpi": 200,
}
ARMS = {  # arms.py's name for each arm, and the figure's
    "turned-generated": "Generated,\nhead turned",
    "ordinary-generated": "Generated,\nfacing camera",
    "turned-real": "Real, head\nturned, repeated",
}


def load(folder: Path, split: str, device: torch.device) -> dict:
    saved = torch.load(folder / f"eval-{split}" / f"embeddings_{split}.pt", weights_only=True)
    parts = {name: saved[name] for name in {"val", split}}
    return {
        "run": saved["run"],
        "emb": {name: part["emb"].to(device) for name, part in parts.items()},
        "labels": parts[split]["labels"].to(device),
        "cohort": saved["cohort"].to(device),
        "unsure direction": unsure_direction(saved["train ruined"].to(device)),
    }


def unsure_photos(run: dict, split: str, share: float) -> torch.Tensor:
    """Which of the split's photos the unsure rule flags, with its cutoff set on val."""
    near = {name: emb @ run["unsure direction"] for name, emb in run["emb"].items()}
    return near[split] >= unsure_cutoff(near["val"], share)


def tar_curves(run: dict, split: str, cohort_k: int) -> tuple[np.ndarray, np.ndarray]:
    """TAR at each FAR in FAR_GRID, scoring pairs by cosine and with cohort normalisation."""
    emb, labels = run["emb"][split], run["labels"]
    as_is = curve(*pair_histograms(emb, labels, cosine), bin_edges())
    score = cohort_normalisation(*cohort_stats(emb, run["cohort"], cohort_k))
    lo, hi = COHORT_RANGE
    fixed = pair_histograms(emb, labels, score, lo=lo, hi=hi)
    return as_is, curve(*fixed, bin_edges(lo, hi))


def density(
    counts: np.ndarray, width: int = 200, lo: float = -1.0, hi: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Bin centres over [lo, hi] and the share of pairs per unit of score, merging width fine bins
    into one."""
    merged = counts.reshape(-1, width).sum(1)
    step = (hi - lo) / len(merged)
    return lo + step * (np.arange(len(merged)) + 0.5), merged / merged.sum() / step


def heading(fig: plt.Figure, text: str) -> None:
    """The figure's title: what it shows, at its top left. tight_layout ignores it, so each figure
    leaves it room."""
    title = fig.suptitle(text, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    title.set_in_layout(False)


def draw_strict_thresholds(runs: list[dict], cfg: DictConfig, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    heading(fig, "Same-person pairs accepted as the threshold gets stricter")
    for run in runs:
        as_is, fixed = tar_curves(run, "test", cfg.eval.cohort_k)
        if run["run"]["head"] == "softmax":
            ax.plot(FAR_GRID, as_is, color=SOFTMAX, lw=1.6)
        else:
            ax.plot(FAR_GRID, as_is, color=ARCFACE, lw=1.6)
            ax.plot(FAR_GRID, fixed, color=FIXED, lw=1.6)
    ax.set_xscale("log")
    ax.set_xlim(1e-2, 1e-6)  # stricter to the right
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda far, _: f"1 in {round(1 / far):,}"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(True)
    ax.set_xlabel("Different-person pairs accepted (FAR): stricter threshold to the right")
    ax.set_ylabel("Same-person pairs accepted (TAR):\nhigher is better")
    for x, y, colour, text in (
        (9e-5, 0.74, FIXED, "ArcFace loss with cohort normalisation"),
        (2.2e-5, 0.35, SOFTMAX, "Softmax loss"),
        (2.2e-5, 0.10, ARCFACE, "ArcFace loss"),
    ):
        ax.plot([x * 1.35, x * 1.12], [y, y], color=colour, lw=3, solid_capstyle="round")
        ax.text(x, y, text, va="center")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "strict_thresholds.png")
    plt.close(fig)


def draw_unreadable_pairs(
    runs: dict[str, dict], cfg: DictConfig, out: Path, normalised: bool
) -> None:
    """The scores of three kinds of pair, one panel per run: cosines, or, if normalised, scores
    after cohort normalisation. Every curve is scaled to the same height, as the unreadable pairs'
    scores after cohort normalisation span a tenth of the others' range."""
    lo, hi = COHORT_RANGE if normalised else (-1.0, 1.0)
    width = 50 if normalised else 200  # fine bins merged into each point drawn
    left, right = (-19, 21) if normalised else (-0.35, 1)
    edges, far = bin_edges(lo, hi), min(cfg.eval.far_targets)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    heading(
        fig,
        "How alike the model finds three kinds of photo pair, after cohort normalisation"
        if normalised
        else "How alike the model finds three kinds of photo pair, as trained",
    )
    for ax, (title, run) in zip(axes, runs.items(), strict=True):
        emb, labels = run["emb"]["test"], run["labels"]
        unsure = unsure_photos(run, "test", cfg.eval.unsure_share)
        score = unsure_score = cosine
        if normalised:
            mean, sd = cohort_stats(emb, run["cohort"], cfg.eval.cohort_k)
            score = cohort_normalisation(mean, sd)
            unsure_score = cohort_normalisation(mean[unsure], sd[unsure])
        same, different = pair_histograms(emb, labels, score, lo=lo, hi=hi)
        _, unreadable = pair_histograms(emb[unsure], labels[unsure], unsure_score, lo=lo, hi=hi)
        tar, threshold = metrics.tar_at_far(edges, edges, far, same, different)
        print(
            f"{title}: {int(unsure.sum())} of {len(emb)} photos flagged, "
            f"{int(unreadable.sum())} different-person pairs of them, "
            f"{unreadable[edges >= threshold].sum() / unreadable.sum():.2%} above the threshold "
            f"{threshold:.3f}; {tar:.1%} of same-person pairs above it"
        )
        for counts, colour, label in (
            (different, DIFFERENT, "Different people, all pairs"),
            (same, SAME, "Same person"),
            (unreadable, UNREADABLE, "Different people, both photos unreadable"),
        ):
            x, y = density(counts, width, lo, hi)
            y = y / y.max()
            ax.fill_between(x, y, color=colour, alpha=0.12, lw=0)
            ax.plot(x, y, color=colour, lw=2, label=label)
        ax.axvline(threshold, color=QUIET, lw=1.5, ls=(0, (4, 2.7)))
        ax.text(
            threshold - 0.012 * (right - left),
            1.5,
            f"threshold {threshold:.{1 if normalised else 2}f}\n"
            f"accepts {tar:.{0 if tar > 0.1 else 1}%} of\nsame-person pairs",
            color=QUIET,
            ha="right",
            va="top",
        )
        ax.set_title(title)
        ax.set_xlim(left, right)
        ax.set_ylim(0, 1.55)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(
            "Score after cohort normalisation (higher: more alike)"
            if normalised
            else "Cosine of the two photos (higher: more alike)"
        )
    axes[0].set_ylabel("Share of pairs (same height)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0, 0.94), ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(out / f"unreadable_pairs{'_normalised' if normalised else ''}.png")
    plt.close(fig)


def draw_turned_heads(rows: list[dict], out: Path) -> None:
    """rows: arms.py's, one per set of pairs and arm."""
    turns = [r for r in rows if r["group"] == "baseline" and r["pairs"].startswith("turn diff")]
    pairs = [r["pairs"] for r in turns]
    largest = pairs[-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3), width_ratios=(1.15, 1))
    heading(fig, "Same-person pairs rejected, without and with photos added to training")
    names = [r["pairs"].removeprefix("turn difference: ") for r in turns]
    names = [n.replace("under 10°", "0–10°").replace("° to ", "–") for n in names]
    names = [n.replace(" and over", " or more") for n in names]
    for side, (arm, colour, label) in enumerate(
        (
            ("baseline", "#9dc8f7", "without added photos"),
            ("turned-generated", SOFTMAX, "with generated turned heads"),
        )
    ):
        values = [100 * r["mean FNMR"] for r in rows if r["group"] == arm and r["pairs"] in pairs]
        at = np.arange(len(names)) + 0.41 * (side - 0.5)
        bars = left.bar(at, values, width=0.38, color=colour, label=label)
        left.bar_label(bars, fmt="%.1f", padding=2, fontsize=9.5)
    left.set_xticks(range(len(names)), names)
    left.set_ylim(0, 80)
    left.set_yticks([])
    left.spines["left"].set_visible(False)
    left.tick_params(axis="x", length=0)
    left.legend(loc="upper left", frameon=False)
    left.set_title("% of pairs rejected: lower is better")
    left.set_xlabel("Difference in head turn between the two photos")

    found = {r["group"]: r for r in rows if r["pairs"] == largest}
    for x, arm in enumerate(ARMS):
        change = 100 * found[arm]["change"]
        low, high = (100 * v for v in found[arm]["95% interval"])
        right.plot([x, x], [low, high], color=SOFTMAX, lw=2, solid_capstyle="round")
        right.plot(x, change, "o", color=SOFTMAX, ms=8)
        right.text(x + 0.1, change + 0.12, f"{change:+.1f}".replace("-", "−"), va="bottom")
    right.axhline(0, color=QUIET, lw=1.2)
    right.set_xticks(range(len(ARMS)), ARMS.values())
    right.set_xlim(-0.5, len(ARMS) - 0.4)
    right.set_ylim(-5, 5)
    right.set_yticks([-4, -2, 2, 4])  # the line at 0 is labelled by hand
    right.text(len(ARMS) - 0.42, 0.12, "no change", color=QUIET, ha="right", va="bottom")
    right.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}".replace("-", "−")))
    right.grid(True, axis="y")
    right.tick_params(axis="x", length=0)
    right.set_title("Change at 40° or more, for each kind of added photo")
    right.set_ylabel("Percentage points")
    right.set_xlabel("Photos added to the training set")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=3)
    fig.savefig(out / "turned_heads.png")
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    draw_turned_heads(json.loads(Path("outputs/m7/arms/arms_test.json").read_text())["rows"], out)
    runs = [load(Path(folder), "test", device) for folder in cfg.compare.runs]
    runs = [run for run in runs if run["run"]["model"] == "iresnet18"]
    first = {run["run"]["head"]: run for run in runs if run["run"]["seed"] == 0}
    titles = {"Trained with ArcFace loss": "arcface", "Trained with softmax loss": "softmax"}
    for normalised in (False, True):
        pairs = {title: first[head] for title, head in titles.items()}
        draw_unreadable_pairs(pairs, cfg, out, normalised)
    draw_strict_thresholds(runs, cfg, out)


if __name__ == "__main__":
    main()
