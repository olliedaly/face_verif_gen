"""Which operations lose most when quantised to int8, for the runs in cfg.edge.runs, measured on
training photos only, so the operations kept in fp32 are chosen without seeing val.

Movement: for each photo, 1 - the cosine between its fp32 embedding and its embedding from a
partly quantised model; 0 means unmoved. It is measured on cfg.edge.sensitivity_photos training
photos outside the calibration and check photos, and on the same photos ruined, since ruined
photos move most.

  1. Alone: each operation quantised on its own, every other one left fp32.
  2. Kept: every operation quantised except the most sensitive k, for k = 0 (all int8) to
     cfg.edge.sensitivity_keep, ranked by their movement alone averaged over the runs. Each
     model's file size and its latency on one thread are measured too.
These two are written to <out_dir>/sensitivity.md and sensitivity.json. With
edge.sensitivity_step=sets instead, every operation is quantised except as each entry of
cfg.edge.sensitivity_sets says (fp32: operations kept in fp32; int16_inputs: operations that
read their input as 16-bit integers), measured the same way, and written to <out_dir>/sets.md and
sets.json.

Needs each run's edge/fp32.onnx and edge/ranges.json, written by edge.py.

  uv run python -m face_verif_gen.edge_sensitivity out_dir=outputs/m8/sensitivity
  uv run python -m face_verif_gen.edge_sensitivity edge.sensitivity_step=sets \
      out_dir=outputs/m8/sensitivity
"""

import json
import tempfile
from pathlib import Path

import hydra
import numpy as np
import onnx
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from onnx import numpy_helper

from face_verif_gen import evaluate
from face_verif_gen.edge import calibration_split, latency, layers, prepare, quantise
from face_verif_gen.fixes import ruiner
from face_verif_gen.model import preprocess
from face_verif_gen.onnx_model import OnnxModel

PHOTOS = ("clean", "ruined")


def sensitivity_photos(n_train: int, ec: DictConfig) -> np.ndarray:
    """Indices of training photos that are neither calibration nor check photos."""
    used = np.concatenate(calibration_split(n_train, ec))
    rest = np.setdiff1d(np.arange(n_train), used)
    rng = np.random.default_rng(ec.sensitivity_seed)
    return np.sort(rng.choice(rest, ec.sensitivity_photos, replace=False))


def embed(path: Path, images: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    model = OnnxModel(path)
    with torch.inference_mode():
        return {name: F.normalize(model(x), dim=1) for name, x in images.items()}


def movement(reference: torch.Tensor, emb: torch.Tensor) -> dict:
    """1 - each photo's cosine with its reference embedding: the mean and the 99th percentile."""
    moved = (1 - (reference * emb).sum(1)).double().numpy()
    return {"mean": float(moved.mean()), "99th percentile": float(np.quantile(moved, 0.99))}


def costs(model: onnx.ModelProto) -> dict[str, dict]:
    """Each operation's multiply-adds for one photo and its weights, by layers()'s names."""
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in list(model.graph.value_info) + list(model.graph.output)
    }
    initializers = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    nodes = {n.name: n for n in model.graph.node}
    result = {}
    for name, node_name in layers(model).items():
        node = nodes[node_name]
        weights = [initializers[i] for i in node.input[1:] if i in initializers]
        multiply_adds = 0
        if node.op_type == "Conv":  # each output value: one multiply-add per weight it reads
            height, width = shapes[node.output[0]][2:]
            multiply_adds = height * width * weights[0].size
        elif node.op_type == "Gemm":
            multiply_adds = weights[0].size
        result[name] = {
            "multiply-adds": multiply_adds,
            "weights": int(sum(w.size for w in weights)),
        }
    return result


def score(per_run: list[dict]) -> float:
    """One number to rank operations by: mean movement, clean and ruined weighted equally,
    averaged over the runs."""
    return float(np.mean([(m["clean"]["mean"] + m["ruined"]["mean"]) / 2 for m in per_run]))


def measure(
    prepared: Path, ranges: Path, ec: DictConfig, images: dict, reference: dict, **which
) -> dict:
    """Movement of a partly quantised model (which: quantise's keep_fp32, only or
    int16_inputs), and, with keep_fp32, its size and latency on one thread."""
    with tempfile.TemporaryDirectory() as tmp:
        variant = Path(tmp) / "variant.onnx"
        quantise(prepared, variant, ec, ranges, **which)
        emb = embed(variant, images)
        result = {p: movement(reference[p], emb[p]) for p in PHOTOS}
        if "keep_fp32" in which:
            result["size MB"] = variant.stat().st_size / 1e6
            timing = latency(variant, 1, ec.sensitivity_latency_runs, 20)
            result["latency ms"] = timing["median ms"]
    return result


def run(cfg: DictConfig) -> dict:
    ec = cfg.edge
    runs = list(ec.runs)
    train = evaluate.dataset(cfg, "train")
    chosen = sensitivity_photos(len(train), ec)
    clean = torch.stack([train[int(i)][0] for i in chosen])
    images = {"clean": preprocess(clean), "ruined": preprocess(ruiner(torch.device("cpu"))(clean))}
    ranges = {r: Path(r) / "edge" / "ranges.json" for r in runs}

    with tempfile.TemporaryDirectory() as tmp:
        prepared = {}
        for k, run_dir in enumerate(runs):
            prepared[run_dir] = Path(tmp) / f"prepared{k}.onnx"
            prepare(Path(run_dir) / "edge" / "fp32.onnx", prepared[run_dir])
        model = onnx.load(str(prepared[runs[0]]))
        references = {r: embed(Path(r) / "edge" / "fp32.onnx", images) for r in runs}

        def measured(run_dir: str, **which) -> dict:
            return measure(
                prepared[run_dir], ranges[run_dir], ec, images, references[run_dir], **which
            )

        results = {"runs": runs, "photos": len(chosen)}
        if ec.sensitivity_step == "sets":
            results["sets"] = {}
            for name, change in {"none (all int8)": {}, **ec.sensitivity_sets}.items():
                fp32 = list(change.get("fp32", []))
                int16 = list(change.get("int16_inputs", []))
                results["sets"][name] = {
                    "fp32": fp32,
                    "int16 inputs": int16,
                    "per run": [measured(r, keep_fp32=fp32, int16_inputs=int16) for r in runs],
                }
            text, stem = sets_report(results), "sets"
        else:
            names = list(layers(model))
            alone = {}
            for run_dir in runs:
                for name in names:
                    alone.setdefault(name, []).append(measured(run_dir, only=[name]))
                print(f"{run_dir}: each operation alone done", flush=True)
            order = sorted(names, key=lambda n: score(alone[n]), reverse=True)
            kept = [[] for _ in range(ec.sensitivity_keep + 1)]
            for run_dir in runs:
                for k in range(ec.sensitivity_keep + 1):
                    kept[k].append(measured(run_dir, keep_fp32=order[:k]))
                print(f"{run_dir}: operations kept in fp32 done", flush=True)
            results |= {
                "order": order,
                "costs": costs(model),
                "alone": alone,
                "kept": [{"fp32": order[:k], "per run": p} for k, p in enumerate(kept)],
            }
            text, stem = report(results), "sensitivity"

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.md").write_text(text + "\n")
    (out / f"{stem}.json").write_text(json.dumps(results, indent=1))
    print(text)
    return results


def mean(per_run: list[dict], *keys: str) -> float:
    values = []
    for m in per_run:
        for key in keys:
            m = m[key]
        values.append(m)
    return float(np.mean(values))


def report(results: dict) -> str:
    cost = results["costs"]
    total_adds = sum(c["multiply-adds"] for c in cost.values())
    n = len(results["runs"])
    lines = [
        "# Sensitivity to int8, on training photos",
        "",
        f"Movement: 1 - the cosine between a photo's fp32 embedding and its embedding from the "
        f"partly quantised model, over {results['photos']} training photos and the same photos "
        f"ruined; the mean over photos, then over {n} runs.",
        "",
        "## Each operation quantised alone",
        "",
        "Most sensitive first. Share: the operation's share of the model's multiply-adds for one "
        "photo. Weights: its weights' size in fp32.",
        "",
        "| Operation | Movement, clean | Movement, ruined | Share of multiply-adds | Weights |",
        "|---|---|---|---|---|",
    ]
    for name in results["order"]:
        per_run, c = results["alone"][name], cost[name]
        share = c["multiply-adds"] / total_adds
        lines.append(
            f"| {name} | {mean(per_run, 'clean', 'mean'):.2e} "
            f"| {mean(per_run, 'ruined', 'mean'):.2e} | {share:.1%} "
            f"| {c['weights'] * 4 / 1e6:.2f} MB |"
        )
    lines += [
        "",
        "## Operations kept in fp32",
        "",
        "Every operation quantised except the first k of the list above. Latency: milliseconds "
        "to embed one photo on one thread, median.",
        "",
        "| k | Added to fp32 | Movement, clean | Movement, ruined | Size | Latency |",
        "|---|---|---|---|---|---|",
    ]
    for k, row in enumerate(results["kept"]):
        per_run = row["per run"]
        added = row["fp32"][-1] if k else "none (all int8)"
        lines.append(
            f"| {k} | {added} | {mean(per_run, 'clean', 'mean'):.2e} "
            f"| {mean(per_run, 'ruined', 'mean'):.2e} | {mean(per_run, 'size MB'):.1f} MB "
            f"| {mean(per_run, 'latency ms'):.1f} ms |"
        )
    return "\n".join(lines)


def sets_report(results: dict) -> str:
    lines = [
        "# Changes from all int8, on training photos",
        "",
        "Every operation quantised to int8 except as the change says: kept in fp32, or reading "
        "its input as 16-bit integers (any other reader of that input gets an 8-bit copy). "
        f"Movement: 1 - the cosine between a photo's "
        f"fp32 embedding and its embedding from the partly quantised model, over "
        f"{results['photos']} training photos and the same photos ruined; the mean over photos, "
        f"then over {len(results['runs'])} runs. Latency: milliseconds to embed one photo on one "
        "thread, median.",
        "",
        "| Change | Movement, clean | Movement, ruined | Size | Latency |",
        "|---|---|---|---|---|",
    ]
    for name, row in results["sets"].items():
        per_run = row["per run"]
        lines.append(
            f"| {name} | {mean(per_run, 'clean', 'mean'):.2e} "
            f"| {mean(per_run, 'ruined', 'mean'):.2e} | {mean(per_run, 'size MB'):.1f} MB "
            f"| {mean(per_run, 'latency ms'):.1f} ms |"
        )
    return "\n".join(lines)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
