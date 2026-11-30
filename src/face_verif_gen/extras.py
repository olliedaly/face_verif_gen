"""M6's evaluation extras for every run in cfg.compare.runs, on cfg.eval.split. No model is needed:
each comes from a run's saved embeddings, results or benchmark scores.

X1  ROC and DET curves, and the equal error rate (EER): where FAR equals FNMR.
X2  The counts each operating point rests on: impostor and genuine pairs, false accepts and false
    rejects at val's thresholds, and how many distinct photos and people the false accepts come
    from. A point with fewer than MIN_ERRORS errors is flagged as too thin to trust.
X3  The FAR val's thresholds reach on the split scored (test only: on val it is the target).
X4  The five benchmarks, so the seed rule says which of them separate which combinations; and
    each difference fold by fold, which covers the benchmark's own sampling of pairs.
X5  1:N identification: one photo of each person enrolled, every other photo searched against
    them. Rank-1 accuracy is the share of searches whose closest enrolled photo is the right
    person; the CMC curve is the share with the right person among the k closest.

The combinations are compared with compare.py's seed rule. Curves are written as JSON and drawn.

  uv run python -m face_verif_gen.extras out_dir=outputs/m6/val
  uv run python -m face_verif_gen.extras eval.split=test out_dir=outputs/m6/test   # once
"""

import json
from pathlib import Path

import hydra
import matplotlib
import numpy as np
import torch
from omegaconf import DictConfig

from face_verif_gen import compare, metrics
from face_verif_gen.cluster import impostor_pairs_above
from face_verif_gen.verify import bin_edges, pair_histograms, pick_faces

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  after choosing the backend that needs no display

FAR_GRID = np.logspace(-7, 0, 141)  # the FARs each curve is stored and drawn at
MIN_ERRORS = 30  # fewer errors than this and a rate rests on too few events
T_10_FOLDS = 2.262  # the t distribution's 97.5th percentile at 9 degrees of freedom: 10 folds
BENCHMARKS = {
    "lfw": "LFW",
    "cfp_fp": "CFP-FP",
    "cplfw": "CPLFW",
    "calfw": "CALFW",
    "agedb_30": "AgeDB-30",
}


def curve(genuine: np.ndarray, impostor: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """TAR at each FAR in FAR_GRID: the highest TAR whose FAR is at most it.

    genuine and impostor are pair counts in the bins whose lower edges are edges.
    """
    _, far, tar = metrics.roc(edges, edges, genuine, impostor)
    return tar[np.searchsorted(far, FAR_GRID, side="right") - 1]


@torch.inference_mode()
def identification(
    emb: torch.Tensor, labels: torch.Tensor, seed: int, max_rank: int, chunk: int = 1024
) -> np.ndarray:
    """The CMC curve: for k = 1 to max_rank, the share of searches whose own person is among the
    k enrolled photos closest to it.

    One photo of each person, chosen at random with seed, is enrolled; every other photo is a
    search. A search's rank is 1 + the number of enrolled photos with a strictly higher cosine
    than its own person's.
    """
    enrolled = torch.as_tensor(pick_faces(labels.cpu().numpy(), 1, seed), device=emb.device)
    searches = torch.ones(len(emb), dtype=torch.bool, device=emb.device)
    searches[enrolled] = False
    searches = searches.nonzero().squeeze(1)
    column = torch.empty(int(labels.max()) + 1, dtype=torch.long, device=emb.device)
    column[labels[enrolled]] = torch.arange(len(enrolled), device=emb.device)
    ranks = []
    for start in range(0, len(searches), chunk):
        rows = searches[start : start + chunk]
        s = emb[rows] @ emb[enrolled].T
        own = s.gather(1, column[labels[rows]][:, None])
        ranks.append(1 + (s > own).sum(1))
    ranks = torch.cat(ranks).cpu().numpy()
    return np.array([(ranks <= k).mean() for k in range(1, max_rank + 1)])


@torch.inference_mode()
def error_counts(
    emb: torch.Tensor,
    labels: torch.Tensor,
    genuine: np.ndarray,
    edges: np.ndarray,
    threshold: float,
) -> dict:
    """At a threshold: the false accepts (impostor pairs at or above it), the distinct photos
    and people they involve, and the false rejects (genuine pairs below it)."""
    i, j, _ = impostor_pairs_above(emb, labels, threshold)
    photos = torch.cat([i, j]).unique()
    return {
        "false accepts": len(i),
        "photos": len(photos),
        "people": len(labels[photos].unique()),
        "false rejects": int(round(genuine[edges < threshold].sum())),
    }


def rows(cfg: DictConfig) -> list[tuple[str, str, str]]:
    """The extras compared across combinations: (key, label, kind), as compare.metrics."""
    fars = [f"{far:g}" for far in cfg.eval.far_targets]
    strictest = fars[-1]
    table = [("X1 EER", "EER", "share")]
    for far in fars:
        table += [
            (f"X2 false accepts at FAR {far}", f"false accepts at FAR {far}", "count"),
            (f"X2 false rejects at FAR {far}", f"false rejects at FAR {far}", "count"),
        ]
    table += [
        (
            f"X2 photos at FAR {strictest}",
            f"photos in the false accepts at FAR {strictest}",
            "count",
        ),
        (
            f"X2 people at FAR {strictest}",
            f"people in the false accepts at FAR {strictest}",
            "count",
        ),
    ]
    table += [(f"X3 FAR reached at FAR {far}", f"FAR reached at FAR {far}", "rate") for far in fars]
    table += [(f"X4 {name}", label, "share") for name, label in BENCHMARKS.items()]
    table += [("X4 average", "benchmark average", "share")]
    table += [
        ("X5 rank-1", "rank-1 accuracy", "share"),
        ("X5 rank-10", "rank-10 accuracy", "share"),
    ]
    return table


def run_extras(
    folder: Path, cfg: DictConfig, device: torch.device
) -> tuple[dict, dict, dict, dict]:
    """One run's label, its extras (keyed as rows), its curves, and its benchmark folds."""
    split, ev = cfg.eval.split, cfg.eval
    saved = torch.load(folder / f"eval-{split}" / f"embeddings_{split}.pt", weights_only=True)
    results = json.loads((folder / f"eval-{split}" / f"results_{split}.json").read_text())
    emb, labels = saved[split]["emb"].to(device), saved[split]["labels"].to(device)
    genuine, impostor = pair_histograms(emb, labels)
    edges = bin_edges()
    extras = {
        "X1 EER": metrics.eer(edges, edges, genuine, impostor),
        "X2 impostor pairs": int(impostor.sum()),
        "X2 genuine pairs": int(genuine.sum()),
    }
    for far in ev.far_targets:
        threshold = results[f"as is: threshold at FAR {far:g}"]  # chosen on val
        counts = error_counts(emb, labels, genuine, edges, threshold)
        extras[f"X2 false accepts at FAR {far:g}"] = counts["false accepts"]
        extras[f"X2 false rejects at FAR {far:g}"] = counts["false rejects"]
        extras[f"X2 photos at FAR {far:g}"] = counts["photos"]
        extras[f"X2 people at FAR {far:g}"] = counts["people"]
        if split != "val":
            extras[f"X3 FAR reached at FAR {far:g}"] = results[
                f"as is: FAR at FAR {far:g}, val threshold"
            ]
    benchmarks, folds = folder / "benchmarks" / "benchmarks.json", {}
    if benchmarks.exists():
        scores = json.loads(benchmarks.read_text())
        folds = {name: scores[name]["folds"] for name in BENCHMARKS}
        for name in BENCHMARKS:
            extras[f"X4 {name}"] = scores[name]["accuracy"]
        extras["X4 average"] = float(np.mean([scores[name]["accuracy"] for name in BENCHMARKS]))
    cmc = identification(emb, labels, ev.gallery_seed, ev.cmc_ranks)
    extras["X5 rank-1"], extras["X5 rank-10"] = float(cmc[0]), float(cmc[9])
    curves = {"tar": curve(genuine, impostor, edges).tolist(), "cmc": cmc.tolist()}
    return saved["run"], extras, curves, folds


def paired_folds(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """b minus a on one benchmark, each (seeds, 10 folds) of accuracies: the mean over folds of
    the difference between the seed means, and its 95% t interval over the folds.

    Every model scores the same pairs in each fold, so the folds pair up: which pairs a fold
    holds moves both models together, and only the difference varies.
    """
    d = np.mean(b, axis=0) - np.mean(a, axis=0)
    if len(d) != 10:
        raise ValueError(f"T_10_FOLDS is for 10 folds, not {len(d)}")
    half = T_10_FOLDS * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def fold_table(runs: list[dict]) -> str:
    """X4's differences fold by fold, for each pair of combinations differing in one thing."""
    groups = compare.combinations(runs)
    pairs = compare.differ_in_one(groups)
    if not pairs or not all("folds" in run for run in runs):
        return ""
    lines = [
        "## X4: benchmark differences, fold by fold",
        "",
        "Mean over the 10 folds of the difference between the combinations' seed means, in "
        "points, with a 95% t interval over the folds. An interval clear of 0 separates them.",
        "",
        "| benchmark | "
        + " | ".join(f"{compare.name(b)} minus {compare.name(a)}" for a, b in pairs)
        + " |",
        "|---" * (len(pairs) + 1) + "|",
    ]
    for key, label in BENCHMARKS.items():
        cells = []
        for a, b in pairs:
            mean, low, high = paired_folds(
                np.array([run["folds"][key] for run in groups[a]]),
                np.array([run["folds"][key] for run in groups[b]]),
            )
            cells.append(f"{100 * mean:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def thin(runs: list[dict], cfg: DictConfig) -> list[str]:
    """Markdown lines naming every run and operating point with fewer than MIN_ERRORS errors."""
    found = []
    for run in runs:
        for far in cfg.eval.far_targets:
            for kind in ("false accepts", "false rejects"):
                n = run["results"][f"X2 {kind} at FAR {far:g}"]
                if n < MIN_ERRORS:
                    name = compare.name((run["model"], run["head"]))
                    found.append(f"- {name}, seed {run['seed']}: {n} {kind} at FAR {far:g}")
    return found


STYLE = {  # colour by head, line by backbone
    "softmax": "tab:blue",
    "arcface": "tab:orange",
    "iresnet18": "-",
    "dinov2": "--",
}


def draw(runs: list[dict], curves: dict, cfg: DictConfig, out: Path) -> None:
    """X1's ROC and DET curves and X5's CMC curve, one line per run, as PNGs in out."""
    split = cfg.eval.split
    far = FAR_GRID
    figures = {
        "roc": ("FAR (impostor pairs accepted)", "TAR (genuine pairs accepted)"),
        "det": ("FAR (impostor pairs accepted)", "FNMR (genuine pairs rejected)"),
        "cmc": ("rank", "share of searches with the right person within the rank"),
    }
    for kind, (xlabel, ylabel) in figures.items():
        fig, ax = plt.subplots(figsize=(7, 5))
        seen = set()
        for run in runs:
            c = curves[run["folder"]]
            combination = (run["model"], run["head"])
            label = compare.name(combination) if combination not in seen else None
            seen.add(combination)
            style = {"color": STYLE[run["head"]], "linestyle": STYLE[run["model"]], "lw": 1.2}
            if kind == "roc":
                ax.plot(far, c["tar"], label=label, **style)
            elif kind == "det":
                ax.plot(far, 1 - np.asarray(c["tar"]), label=label, **style)
            else:
                ax.plot(range(1, len(c["cmc"]) + 1), c["cmc"], label=label, **style)
        if kind in ("roc", "det"):
            ax.set_xscale("log")
            ax.set_xlim(1e-6, 1)
            for target in cfg.eval.far_targets:
                ax.axvline(target, color="0.8", lw=0.8, zorder=0)
        if kind == "det":
            ax.set_yscale("log")
            ax.set_ylim(1e-3, 1)
            ax.plot([1e-3, 1], [1e-3, 1], color="0.6", lw=0.8, ls=":", label="FAR = FNMR")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{kind.upper()} on {split}, every seed")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{kind}_{split}.png", dpi=150)
        plt.close(fig)


def run(cfg: DictConfig) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs, curves = [], {}
    for folder in map(Path, cfg.compare.runs):
        label, extras, curves[str(folder)], folds = run_extras(folder, cfg, device)
        runs.append({**label, "folder": str(folder), "results": extras})
        if folds:
            runs[-1]["folds"] = folds
    split = cfg.eval.split
    markdown, numbers = compare.report(runs, cfg, rows(cfg), f"Evaluation extras on {split}")
    folds = fold_table(runs)
    if folds:
        markdown += "\n\n" + folds
    flagged = thin(runs, cfg)
    markdown += f"\n\n## Operating points resting on fewer than {MIN_ERRORS} errors\n\n"
    markdown += "\n".join(flagged) if flagged else "None."
    (out / f"extras_{split}.md").write_text(markdown + "\n")
    numbers["curves"] = {"far": FAR_GRID.tolist(), "runs": curves}
    (out / f"extras_{split}.json").write_text(json.dumps(numbers, indent=1))
    draw(runs, curves, cfg, out)
    print(markdown)
    return numbers


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
