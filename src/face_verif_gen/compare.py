"""Rebuild every run's results from its saved embeddings, and compare the combinations.

Each entry of cfg.compare.runs is a training run's folder holding
eval-<split>/embeddings_<split>.pt, written by evaluate.py. Every number is recomputed from those
files, so this one command rebuilds all the results. A combination is a backbone and a head; its
runs differ only in seed.

Two combinations that differ in one thing only, the backbone or the head, are compared. Pairing
every seed of one with every seed of the other gives 9 differences with three seeds each. A
difference counts only if all of them have the same sign and their mean is bigger than the largest
gap between two seeds of either combination (predictions.md).

  uv run python -m face_verif_gen.compare                          # val, configs/compare/m5.yaml
  uv run python -m face_verif_gen.compare eval.split=test          # once, in M6
  uv run python -m face_verif_gen.compare compare.rescore=false    # reuse results_<split>.json
"""

import itertools
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from face_verif_gen import evaluate

NAMES = {"iresnet18": "IResNet-18", "dinov2": "DINOv2", "softmax": "softmax", "arcface": "ArcFace"}
# Combinations are listed, and differences taken, in this order: so a difference reads
# "ArcFace minus softmax" or "IResNet-18 minus DINOv2".
ORDER = {"dinov2": 0, "iresnet18": 1, "softmax": 0, "arcface": 1}


def metrics(cfg: DictConfig) -> list[tuple[str, str, str]]:
    """The numbers compared: (results key, label, kind). A share is shown as a percentage and
    its differences in points; a cosine to 3 places; a count as it is."""
    strictest = f"{min(cfg.eval.far_targets):g}"
    rows = [
        (f"as is: TAR at FAR {far:g}, val threshold", f"TAR at FAR {far:g}", "share")
        for far in cfg.eval.far_targets
    ]
    return rows + [
        ("UI tightness", "UI tightness", "cosine"),
        ("UI share", "UI share", "share"),
        (f"unsure rule: lift at FAR {strictest}", f"unsure rule lift at FAR {strictest}", "share"),
        (
            f"cohort normalisation: lift at FAR {strictest}",
            f"cohort normalisation lift at FAR {strictest}",
            "share",
        ),
        ("top impostor pairs: photos", "photos in the top impostor pairs", "count"),
        ("culprit overlap", "culprit overlap", "share"),
    ]


def show(value: float, kind: str, difference: bool = False) -> str:
    """A share as a percentage, its differences in points; a cosine to 3 places; a rate such as
    a FAR in scientific notation; a count as it is."""
    if kind == "rate":
        return f"{value:+.1e}" if difference else f"{value:.1e}"
    if kind == "share":
        return f"{100 * value:+.1f} points" if difference else f"{value:.1%}"
    if kind == "cosine":
        return f"{value:+.3f}"
    return f"{value:+g}" if difference else f"{value:g}"


def load_runs(cfg: DictConfig, device: torch.device) -> list[dict]:
    """Each run's label and results, rescored from its embeddings unless cfg.compare.rescore is
    false. Two runs with the same backbone, head and seed are refused."""
    split = cfg.eval.split
    runs, seen = [], set()
    for folder in map(Path, cfg.compare.runs):
        evaluation = folder / f"eval-{split}"
        saved = torch.load(evaluation / f"embeddings_{split}.pt", weights_only=True)
        label = saved["run"]
        key = (label["model"], label["head"], label["seed"])
        if key in seen:
            raise SystemExit(f"Two runs of {key}: {folder} and an earlier one")
        seen.add(key)
        if cfg.compare.rescore:
            results = evaluate.score(saved, cfg, device)
        else:
            results = json.loads((evaluation / f"results_{split}.json").read_text())
        runs.append({**label, "folder": str(folder), "results": results})
    return runs


def combinations(runs: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Runs grouped by (backbone, head), each group in seed order."""

    def key(run: dict) -> tuple:
        model, head, seed = run["model"], run["head"], run["seed"]
        return (ORDER.get(model, 2), model, ORDER.get(head, 2), head, seed is None, seed or 0)

    groups = {}
    for run in sorted(runs, key=key):
        groups.setdefault((run["model"], run["head"]), []).append(run)
    return groups


def differ_in_one(groups: dict) -> list[tuple[tuple, tuple]]:
    """Pairs of combinations with the same backbone or the same head, but not both."""
    return [
        (a, b) for a, b in itertools.combinations(groups, 2) if (a[0] == b[0]) != (a[1] == b[1])
    ]


def difference(a: list[float], b: list[float]) -> dict:
    """b minus a over every pairing of a seed of a with a seed of b, and whether it counts."""
    diffs = np.subtract.outer(b, a).ravel()
    gap = max(max(a) - min(a), max(b) - min(b))
    same_sign = bool((diffs > 0).all() or (diffs < 0).all())
    return {
        "mean": float(diffs.mean()),
        "smallest": float(diffs.min()),
        "largest": float(diffs.max()),
        "largest seed gap": float(gap),
        "same sign": same_sign,
        "counts": same_sign and abs(float(diffs.mean())) > gap,
    }


def name(combination: tuple[str, str]) -> str:
    return " ".join(NAMES.get(part, str(part)) for part in combination)


def values(group: list[dict], key: str) -> list[float]:
    """The runs' values of one metric, leaving out the runs without one."""
    return [run["results"][key] for run in group if run["results"].get(key) is not None]


def report(
    runs: list[dict], cfg: DictConfig, rows: list | None = None, title: str | None = None
) -> tuple[str, dict]:
    """The Markdown tables, and every number in them, for the metrics in rows (key, label, kind):
    metrics(cfg) unless given."""
    groups = combinations(runs)
    # A run can lack a metric: the culprit reference run has no culprit overlap, and a run with
    # no impostor pair at the threshold has no top impostor pairs. It shows as "–" and leaves
    # its combination a seed short for that metric. A metric no run has is left out.
    rows = [m for m in (metrics(cfg) if rows is None else rows) if values(runs, m[0])]
    needed = cfg.compare.seeds_needed
    lines = [f"# {title or f'Results on {cfg.eval.split}'}", ""]

    short = [
        f"- {name(c)}: seeds {[run['seed'] for run in group]}"
        for c, group in groups.items()
        if len(group) < needed
    ]
    if short:
        lines += [f"Fewer than {needed} seeds, so no difference between them counts yet:", ""]
        lines += [*short, ""]

    with_reference = [run["results"] for run in runs if run["results"].get("culprit reference")]
    if with_reference and "culprit overlap" in [key for key, _, _ in rows]:
        r = with_reference[0]
        ref = r["culprit reference"]
        lines += [
            f"Culprit overlap: the share of a run's top {r['culprit pairs']} impostor pairs on "
            f"val that include one of the {r['culprit reference photos']} photos in "
            f"{name((ref['model'], ref['head']))} seed {ref['seed']}'s. Pairs drawn at random "
            f"would give about {r['culprit overlap by chance']:.1%}. That run itself has none.",
            "",
        ]

    lines += ["## Runs", "", "| run | " + " | ".join(label for _, label, _ in rows) + " |"]
    lines.append("|---" * (len(rows) + 1) + "|")
    for run in runs:
        cells = [
            "–" if run["results"].get(key) is None else show(run["results"][key], kind)
            for key, _, kind in rows
        ]
        title = f"{name((run['model'], run['head']))}, seed {run['seed']}"
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    lines += ["", "## Combinations: mean over seeds [smallest, largest]", ""]
    lines += ["| combination | " + " | ".join(label for _, label, _ in rows) + " |"]
    lines.append("|---" * (len(rows) + 1) + "|")
    for combination, group in groups.items():
        cells = []
        for key, _, kind in rows:
            found = values(group, key)
            if not found:
                cells.append("–")
                continue
            spread = f"[{show(min(found), kind)}, {show(max(found), kind)}]"
            cell = f"{show(float(np.mean(found)), kind)} {spread}"
            if len(found) < len(group):
                cell += f" ({len(found)} of {len(group)} seeds)"
            cells.append(cell)
        seeds = f"{len(group)} seed" + ("s" if len(group) > 1 else "")
        lines.append(f"| {name(combination)} ({seeds}) | " + " | ".join(cells) + " |")

    comparisons = {}
    for a, b in differ_in_one(groups):
        title = f"{name(b)} minus {name(a)}"
        lines += ["", f"## {title}", ""]
        lines += [
            "| | mean difference [smallest, largest] | largest seed gap | counts |",
            "|---|---|---|---|",
        ]
        comparisons[title] = {}
        for key, label, kind in rows:
            found_a, found_b = values(groups[a], key), values(groups[b], key)
            if not found_a or not found_b:
                lines.append(f"| {label} | – | – | – |")
                continue
            d = difference(found_a, found_b)
            comparisons[title][key] = d
            enough = len(found_a) >= needed and len(found_b) >= needed
            spread = f"[{show(d['smallest'], kind, True)}, {show(d['largest'], kind, True)}]"
            counts = ("yes" if d["counts"] else "no") if enough else "too few seeds"
            lines.append(
                f"| {label} | {show(d['mean'], kind, True)} {spread} | "
                f"{show(d['largest seed gap'], kind, True).lstrip('+')} | {counts} |"
            )
    return "\n".join(lines), {"runs": runs, "comparisons": comparisons}


def run(cfg: DictConfig) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.compare.get("culprit_reference"):
        cfg.eval.culprit_reference = cfg.compare.culprit_reference
    markdown, numbers = report(load_runs(cfg, device), cfg)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"compare_{cfg.eval.split}.md").write_text(markdown + "\n")
    (out / f"compare_{cfg.eval.split}.json").write_text(json.dumps(numbers, indent=1))
    print(markdown)
    return numbers


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
