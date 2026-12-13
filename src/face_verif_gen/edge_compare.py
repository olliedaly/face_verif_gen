"""What quantising each run to int8 (edge.py) changes, for the runs in cfg.edge.runs.

A run's fp32 results are its eval-<split>/ and benchmarks/ folders, made from the PyTorch model;
its int8 results are <folder>/eval-<split>/ and <folder>/benchmarks/, made from <folder>/int8.onnx,
where <folder> is cfg.edge.folder. Reports:
  - FNMR with cohort normalisation at each FAR, each model at its own threshold set on val, and
    int8's change in the mean over runs, with a 95% interval over resampled people;
  - on val, the FAR int8 reaches at fp32's threshold, as when a quantised model replaces the
    original and the threshold is kept;
  - how far quantising moves each photo's embedding: the cosine between its fp32 and int8
    embeddings, for the scored photos and for the same photos ruined;
  - benchmark accuracies, file sizes and latencies, from benchmarks.json and edge.json.
Writes <out_dir>/edge_<split>.md and edge_<split>.json.

  uv run python -m face_verif_gen.edge_compare out_dir=outputs/m8
  uv run python -m face_verif_gen.edge_compare eval.split=test out_dir=outputs/m8   (once)
"""

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from face_verif_gen import metrics
from face_verif_gen.arms import change_table
from face_verif_gen.fixes import COHORT_RANGE, cohort_normalisation, cohort_stats
from face_verif_gen.slices import judge_run, same_person_pairs
from face_verif_gen.verify import bin_edges, pair_histograms

FORMATS = ("fp32", "int8")
EVERY_PAIR = "all same-person pairs"


def folder(run: str, form: str, edge: str) -> Path:
    """Where a run's results are: fp32's in the run's folder, int8's in its edge folder."""
    return Path(run) / edge if form == "int8" else Path(run)


def load(run: str, form: str, split: str, edge: str) -> dict:
    path = folder(run, form, edge) / f"eval-{split}" / f"embeddings_{split}.pt"
    return torch.load(path, weights_only=True)


def far_at_threshold(saved: dict, threshold: float, cfg: DictConfig, device) -> float:
    """The share of val's different-person pairs whose cohort-normalised score is at or above
    threshold."""
    emb, labels = saved["val"]["emb"].to(device), saved["val"]["labels"].to(device)
    mean, sd = cohort_stats(emb, saved["cohort"].to(device), cfg.eval.cohort_k)
    genuine, impostor = pair_histograms(
        emb, labels, cohort_normalisation(mean, sd), None, *COHORT_RANGE
    )
    edges = bin_edges(*COHORT_RANGE)
    return float(metrics.rates_at_threshold(edges, edges, threshold, genuine, impostor)[1])


def movement(fp32: torch.Tensor, int8: torch.Tensor) -> dict:
    """The cosine between each photo's fp32 and int8 embeddings, both unit length: median, 1st
    percentile and lowest."""
    cos = (fp32 * int8).sum(1).double().numpy()
    return {
        "median": float(np.median(cos)),
        "1st percentile": float(np.quantile(cos, 0.01)),
        "lowest": float(cos.min()),
    }


def compare(cfg: DictConfig, device: torch.device) -> dict:
    split, runs, edge = cfg.eval.split, list(cfg.edge.runs), cfg.edge.folder
    saved = {(run, form): load(run, form, split, edge) for run in runs for form in FORMATS}
    for run in runs:
        if saved[run, "fp32"][split]["paths"] != saved[run, "int8"][split]["paths"]:
            raise SystemExit(f"{run}: fp32 and int8 scored different photos")
    results = {
        "split": split,
        "runs": runs,
        "folder": edge,
        "FNMR": {},
        "int8 FAR at fp32 threshold": {},
    }

    labels = saved[runs[0], "fp32"][split]["labels"].numpy()
    people = labels[same_person_pairs(labels)[0]]
    for far in cfg.eval.far_targets:
        at_far = OmegaConf.merge(cfg, {"gap": {"far": far}})
        judged = {
            form: [judge_run(saved[run, form], at_far, device, split) for run in runs]
            for form in FORMATS
        }
        rejected = {form: np.stack([j["rejected"] for j in judged[form]]) for form in FORMATS}
        table = change_table(
            {EVERY_PAIR: np.ones(len(people), bool)}, people, rejected, cfg.eval.n_resamples
        )
        results["FNMR"][f"{far:g}"] = table.to_dict("records")
        if split == "val":
            results["int8 FAR at fp32 threshold"][f"{far:g}"] = [
                far_at_threshold(saved[run, "int8"], j["threshold"], cfg, device)
                for run, j in zip(runs, judged["fp32"], strict=True)
            ]

    results["movement"] = {
        photos: [
            movement(saved[run, "fp32"][split][key], saved[run, "int8"][split][key]) for run in runs
        ]
        for photos, key in (("scored photos", "emb"), ("ruined", "ruined"))
    }
    results["benchmarks"] = {
        form: [
            json.loads((folder(run, form, edge) / "benchmarks" / "benchmarks.json").read_text())
            for run in runs
        ]
        for form in FORMATS
    }
    results["edge"] = [json.loads((Path(run) / edge / "edge.json").read_text()) for run in runs]
    return results


def mean_and_range(values: list[float], scale: float = 100, places: int = 1) -> str:
    """The mean of values, then the lowest and highest in brackets."""
    v = np.array(values) * scale
    return f"{v.mean():.{places}f} [{v.min():.{places}f}, {v.max():.{places}f}]"


def report(results: dict, benchmarks: list[str]) -> str:
    split, n = results["split"], len(results["runs"])
    settings = results["edge"][0]["settings"]
    kept, wide = settings.get("keep_fp32") or [], settings.get("int16_inputs") or []
    changes = [f"{', '.join(kept)} kept in fp32"] if kept else []
    if wide:
        changes.append(
            f"{', '.join(wide)} reading its input as 16-bit integers "
            "(its input's other readers get an 8-bit copy)"
        )
    lines = [
        f"# int8 against fp32 on {split}",
        "",
        f"int8: each run's {results['folder']}/int8.onnx, with "
        + ("; ".join(changes) + "." if changes else "every operation quantised."),
        f"Each number is the mean of {n} runs, then the lowest and highest run in brackets.",
        "",
        "## FNMR",
        "",
        "The share of same-person pairs rejected, with cohort normalisation, each model at its own "
        "threshold set on val. Change: int8's mean minus fp32's, in points, with its 95% interval "
        f"over resampled {split} people.",
        "",
        "| FAR | fp32 | int8 | Change |",
        "|---|---|---|---|",
    ]
    for far, rows in results["FNMR"].items():
        fp32, int8 = rows
        lo, hi = int8["95% interval"]
        lines.append(
            f"| {far} | {mean_and_range(fp32['FNMR per run'])}% "
            f"| {mean_and_range(int8['FNMR per run'])}% "
            f"| {100 * int8['change']:+.2f} ({100 * lo:+.2f} to {100 * hi:+.2f}) |"
        )
    if results["int8 FAR at fp32 threshold"]:
        lines += [
            "",
            "## int8 at fp32's threshold",
            "",
            "The FAR int8 reaches on val at the threshold fp32 sets there, as a multiple of the "
            "target FAR.",
            "",
            "| Target FAR | int8's FAR, times the target |",
            "|---|---|",
        ]
        for far, reached in results["int8 FAR at fp32 threshold"].items():
            ratio = [r / float(far) for r in reached]
            lines.append(f"| {far} | {mean_and_range(ratio, scale=1, places=2)} |")
    lines += [
        "",
        "## Embedding movement",
        "",
        "The cosine between each photo's fp32 and int8 embeddings; 1 means unmoved.",
        "",
        "| Photos | Median | 1st percentile | Lowest |",
        "|---|---|---|---|",
    ]
    for photos, per_run in results["movement"].items():
        cells = [
            mean_and_range([m[key] for m in per_run], scale=1, places=4)
            for key in ("median", "1st percentile", "lowest")
        ]
        lines.append(f"| {photos} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Benchmarks",
        "",
        "Accuracy, mean of 10 folds.",
        "",
        "| | " + " | ".join(benchmarks) + " |",
        "|---" * (len(benchmarks) + 1) + "|",
    ]
    for form in FORMATS:
        per_run = results["benchmarks"][form]
        cells = [
            mean_and_range([b[name]["accuracy"] for b in per_run], places=2) for name in benchmarks
        ]
        lines.append(f"| {form} | " + " | ".join(f"{c}%" for c in cells) + " |")
    edge = results["edge"]
    threads = list(edge[0]["fp32"]["latency"])
    lines += [
        "",
        "## Size and latency",
        "",
        f"Milliseconds to embed one photo on {edge[0]['cpu']} (ONNX Runtime "
        f"{edge[0]['onnxruntime']}): the median of {edge[0]['settings']['latency_runs']} calls.",
        "",
        "| | Size | " + " | ".join(f"Latency, {t}" for t in threads) + " |",
        "|---" * (len(threads) + 2) + "|",
    ]
    for form in FORMATS:
        size = edge[0][form]["size MB"]
        cells = [
            mean_and_range([e[form]["latency"][t]["median ms"] for e in edge], scale=1)
            for t in threads
        ]
        lines.append(f"| {form} | {size:.1f} MB | " + " | ".join(f"{c} ms" for c in cells) + " |")
    return "\n".join(lines)


def run(cfg: DictConfig) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = compare(cfg, device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = report(results, list(cfg.eval.benchmarks.names))
    (out / f"edge_{cfg.eval.split}.md").write_text(text + "\n")
    (out / f"edge_{cfg.eval.split}.json").write_text(json.dumps(results, indent=1))
    print(text)
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
