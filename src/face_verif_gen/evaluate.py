"""Evaluate a model on people it never saw in training.

TAR at each FAR on the evaluated split, with 95% intervals over its people; the same with the
unsure rule and with cohort normalisation; and the cluster metrics. Thresholds are chosen on val
and applied to the evaluated split, as a deployed system sets its threshold before it meets the
people it will see. Each split's own TAR at FAR is reported too.

The model's embeddings of every photo used are saved to embeddings_<split>.pt, and every number is
computed from them, so scoring that file again rebuilds the results exactly, without the model.

  uv run python -m face_verif_gen.evaluate eval.weights=outputs/<date>/<time>/checkpoint.pt
  uv run python -m face_verif_gen.evaluate eval.weights=... eval.split=test   (once, at the end)
  uv run python -m face_verif_gen.evaluate eval.embeddings=<out_dir>/embeddings_val.pt
"""

import json
from functools import partial
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from face_verif_gen import metrics
from face_verif_gen.cluster import (
    culprit_overlap,
    top_impostor_pairs,
    top_pairs,
    ui_share,
    ui_tightness,
)
from face_verif_gen.data import FaceDataset
from face_verif_gen.fixes import (
    COHORT_RANGE,
    cohort_normalisation,
    cohort_stats,
    ruiner,
    unsure_cutoff,
    unsure_direction,
    unsure_rule,
)
from face_verif_gen.model import DINOv2Face, IResNet, load_adaface
from face_verif_gen.onnx_model import OnnxModel, run_info
from face_verif_gen.verify import (
    bin_edges,
    cosine,
    embed,
    pair_histograms,
    pick_faces,
    subject_bootstrap,
)

FIXES = ("as is", "unsure rule", "cohort normalisation")
# The eval settings that decide which photos are embedded, and how. Scoring saved embeddings with
# any of these changed would apply them to photos chosen under the old ones.
EMBEDDING_SETTINGS = (
    "split",
    "per_identity",
    "face_seed",
    "ruined_per_identity",
    "ruined_seed",
    "cohort_per_identity",
    "cohort_seed",
)


def load_model(cfg: DictConfig) -> torch.nn.Module:
    """The model cfg.eval.weights names: a checkpoint or model.pt from train.py, a checkpoint
    from i_use_arc_btw's train.py (DINOv2), adaface, or an .onnx file from edge.py, which runs on
    the CPU whatever device the model is moved to."""
    if cfg.eval.weights == "adaface":
        return load_adaface(cfg.eval.adaface_checkpoint)
    if str(cfg.eval.weights).endswith(".onnx"):
        return OnnxModel(cfg.eval.weights)
    checkpoint = torch.load(cfg.eval.weights, map_location="cpu")
    if "embedder" in checkpoint:  # i_use_arc_btw's
        model = DINOv2Face()
        model.load_state_dict(checkpoint["embedder"])
        return model
    model = IResNet()
    model.load_state_dict(checkpoint["model"])
    return model


def trained_with(cfg: DictConfig) -> dict:
    """The backbone, head and seed of the run that made cfg.eval.weights; None where unknown.
    An .onnx file's also has its precision, such as int8."""
    if cfg.eval.weights == "adaface":
        return {"model": "iresnet18", "head": "adaface", "seed": None}
    if str(cfg.eval.weights).endswith(".onnx"):
        return run_info(cfg.eval.weights)
    checkpoint = torch.load(cfg.eval.weights, map_location="cpu", mmap=True)
    if "embedder" in checkpoint:  # i_use_arc_btw's, whose seed was always 0 before M5
        args = checkpoint["args"]
        return {"model": "dinov2", "head": args["head"], "seed": args.get("seed", 0)}
    config = checkpoint.get("config")
    if config is None:  # a checkpoint not written by train.py, e.g. the M3 lab's
        return {"model": cfg.model.name, "head": None, "seed": None}
    return {
        "model": config["model"]["name"],
        "head": config["head"]["name"],
        "seed": config["seed"],
    }


def dataset(cfg: DictConfig, split: str) -> FaceDataset:
    d = cfg.data
    return FaceDataset(d.manifest, d.root, d.split_file, split, array=d.array)


def embed_photos(model: torch.nn.Module, cfg: DictConfig, device: torch.device) -> dict:
    """The model's embedding of every photo the evaluation uses, on the CPU.

    The results depend on the model only through these, so score rebuilds them all from this:
      "train ruined": ruined training photos, for the unsure direction;
      "cohort": the cohort's training photos;
      "val", and cfg.eval.split if it isn't val: "emb", "labels" and "paths" of the photos scored;
        the evaluated split also has "ruined", the same photos ruined, for UI tightness;
      "settings": the values of EMBEDDING_SETTINGS used.
    The model must be in eval mode.
    """
    ev = cfg.eval
    embed_ = partial(
        embed, model, device=device, batch_size=ev.batch_size, num_workers=ev.num_workers
    )
    # Both fixes are built from training photos only.
    train = dataset(cfg, "train")
    ruined = pick_faces(train.labels, ev.ruined_per_identity, ev.ruined_seed)
    cohort = pick_faces(train.labels, ev.cohort_per_identity, ev.cohort_seed)
    saved = {
        "settings": {key: ev[key] for key in EMBEDDING_SETTINGS},
        "train ruined": embed_(train, ruined, degrade=ruiner(device)).cpu(),
        "cohort": embed_(train, cohort).cpu(),
    }
    for name in dict.fromkeys(["val", ev.split]):  # val once when evaluating val
        ds = dataset(cfg, name)
        faces = pick_faces(ds.labels, ev.per_identity, ev.face_seed)
        saved[name] = {
            "emb": embed_(ds, faces).cpu(),
            "labels": torch.as_tensor(ds.labels[faces]),
            "paths": ds.paths[faces].tolist(),
        }
        if name == ev.split:
            saved[name]["ruined"] = embed_(ds, faces, degrade=ruiner(device)).cpu()
    return saved


def score(saved: dict, cfg: DictConfig, device: torch.device) -> dict:
    """Every number in the results table for cfg.eval.split, from embed_photos's output."""
    ev = cfg.eval
    changed = [key for key in EMBEDDING_SETTINGS if saved["settings"][key] != ev[key]]
    if changed:
        raise SystemExit(
            f"Can't score these embeddings: {', '.join(changed)} differ from the settings they "
            "were made with. Embed again."
        )
    fars = list(ev.far_targets)
    strictest = min(fars)
    direction = unsure_direction(saved["train ruined"].to(device))
    cohort = saved["cohort"].to(device)

    splits = {}
    for name in dict.fromkeys(["val", ev.split]):
        emb = saved[name]["emb"].to(device)
        mean, sd = cohort_stats(emb, cohort, ev.cohort_k)
        splits[name] = {
            "emb": emb,
            "near": emb @ direction,
            "labels": saved[name]["labels"].to(device),
            "paths": np.array(saved[name]["paths"]),
            "mean": mean,
            "sd": sd,
        }
    cutoff = unsure_cutoff(splits["val"]["near"], ev.unsure_share)

    def scorer(fix: str, s: dict):
        if fix == "as is":
            return cosine, (-1.0, 1.0)
        if fix == "unsure rule":
            return unsure_rule(s["near"], cutoff), (-1.0, 1.0)
        return cohort_normalisation(s["mean"], s["sd"]), COHORT_RANGE

    def histograms(fix: str, split: str, weights=None):
        pair_score, (lo, hi) = scorer(fix, splits[split])
        s = splits[split]
        return pair_histograms(s["emb"], s["labels"], pair_score, weights, lo, hi)

    def edges(fix: str) -> np.ndarray:
        return bin_edges(*scorer(fix, splits["val"])[1])

    ev_split = splits[ev.split]
    results = {
        "run": saved.get("run"),  # which model made the embeddings, when known
        "split": ev.split,
        "FAR targets": fars,
        "photos": len(ev_split["emb"]),
        "people": int(ev_split["labels"].max()) + 1,
        "unsure cutoff": cutoff,
    }
    thresholds = {}  # (fix, far) -> chosen on val
    for fix in FIXES:
        on_val, on_split = histograms(fix, "val"), histograms(fix, ev.split)
        results.setdefault("genuine pairs", int(on_split[0].sum()))
        results.setdefault("impostor pairs", int(on_split[1].sum()))
        e = edges(fix)
        if fix == "as is":
            genuine = on_split[0]
            middle = np.searchsorted(np.cumsum(genuine), genuine.sum() / 2)
            results["median genuine cosine"] = float(e[middle])  # to the bin, 1e-4
        for far in fars:
            _, thresholds[fix, far] = metrics.tar_at_far(e, e, far, *on_val)
            tar, achieved = metrics.rates_at_threshold(e, e, thresholds[fix, far], *on_split)
            own_tar, _ = metrics.tar_at_far(e, e, far, *on_split)
            results[f"{fix}: threshold at FAR {far:g}"] = float(thresholds[fix, far])
            results[f"{fix}: TAR at FAR {far:g}, val threshold"] = tar
            results[f"{fix}: FAR at FAR {far:g}, val threshold"] = achieved
            results[f"{fix}: TAR at FAR {far:g}"] = own_tar

    # Intervals over the evaluated split's people. Each resample sets every threshold again at
    # exactly its FAR, so all three are compared at the same FAR. The fix lifts come from the
    # same resamples, so their intervals are paired.
    def statistic(weights: torch.Tensor) -> np.ndarray:
        tars = {}
        for fix in FIXES:
            e = edges(fix)
            on_split = histograms(fix, ev.split, weights)
            for far in fars:
                tars[fix, far] = metrics.tar_at_far(e, e, far, *on_split)[0]
        lifts = [tars[fix, strictest] - tars["as is", strictest] for fix in FIXES[1:]]
        return np.array([tars[fix, far] for fix in FIXES for far in fars] + lifts)

    low, high = subject_bootstrap(statistic, results["people"], ev.n_resamples, seed=0)
    names = [f"{fix}: TAR at FAR {far:g}" for fix in FIXES for far in fars]
    names += [f"{fix}: lift at FAR {strictest:g}" for fix in FIXES[1:]]
    for fix in FIXES[1:]:
        lift = results[f"{fix}: TAR at FAR {strictest:g}"]
        lift -= results[f"as is: TAR at FAR {strictest:g}"]
        results[f"{fix}: lift at FAR {strictest:g}"] = lift
    for name, lo, hi in zip(names, low, high, strict=True):
        results[f"{name}, 95% interval"] = [float(lo), float(hi)]

    # Cluster metrics. Emergence is tracked during training instead.
    ruined_split = saved[ev.split]["ruined"].to(device)
    results["UI tightness"] = ui_tightness(ev_split["emb"], ruined_split, ev_split["labels"])
    top_pair_inputs = (
        ev_split["emb"],
        ev_split["labels"],
        thresholds["as is", strictest],
        ev_split["near"] >= cutoff,
    )
    results["UI share"] = ui_share(*top_pair_inputs)
    for key, value in top_pairs(*top_pair_inputs).items():
        results[f"top impostor pairs: {key}"] = value
    val = splits["val"]
    i, j = top_impostor_pairs(val["emb"], val["labels"], ev.culprit_pairs)
    culprit = torch.cat([i, j]).unique().cpu().numpy()
    results["culprit pairs"] = len(i)
    results["culprit photos"] = sorted(val["paths"][culprit].tolist())
    if ev.culprit_reference:
        reference = json.loads(Path(ev.culprit_reference).read_text())
        if not reference.get("run"):
            raise SystemExit(
                f"{ev.culprit_reference} doesn't say which run it is from. Score that run again."
            )
        photos = set(reference["culprit photos"])
        in_reference = torch.as_tensor([p in photos for p in val["paths"]], device=i.device)
        n, k = len(in_reference), int(in_reference.sum())
        results["culprit reference"] = reference["run"]
        results["culprit reference photos"] = k
        # The share if each pair's two photos were drawn at random from val.
        results["culprit overlap by chance"] = 1 - (n - k) * (n - k - 1) / (n * (n - 1))
        # The reference run would score 100% against itself.
        is_reference = reference["run"] == saved.get("run")
        results["culprit overlap"] = None if is_reference else culprit_overlap(i, j, in_reference)
    return results


def table(results: dict) -> str:
    """The results as Markdown: one row per fix, TAR at each FAR with its interval."""
    fars = [f"{far:g}" for far in results["FAR targets"]]
    lines = [
        f"{results['split']}: {results['people']:,} people, {results['photos']:,} photos, "
        f"{results['genuine pairs']:,} genuine and {results['impostor pairs']:,} impostor "
        "pairs",
        "",
        "| | " + " | ".join(f"TAR at FAR {f}" for f in fars) + " |",
        "|---" * (len(fars) + 1) + "|",
    ]
    for fix in FIXES:
        cells = []
        for f in fars:
            tar = results[f"{fix}: TAR at FAR {f}"]
            lo, hi = results[f"{fix}: TAR at FAR {f}, 95% interval"]
            cells.append(f"{tar:.1%} [{lo:.1%}, {hi:.1%}]")
        lines.append(f"| {fix} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"UI tightness {results['UI tightness']:+.3f}, UI share {results['UI share']:.1%}",
    ]
    strictest = fars[-1]
    top = {
        key.removeprefix("top impostor pairs: "): value
        for key, value in results.items()
        if key.startswith("top impostor pairs: ")
    }
    if top["pairs"]:
        lo, hi = top["cosines"]
        threshold = results[f"as is: threshold at FAR {strictest}"]
        lines.append(
            f"top impostor pairs, at or above the FAR {strictest} threshold of {threshold:.3f}: "
            f"{top['pairs']:,} pairs among {top['photos']:,} photos, "
            f"{top['photos flagged unsure']:,} of them flagged unsure; both photos unsure in "
            f"{top['share with both photos unsure']:.1%} of the pairs; "
            f"cosines {lo:.3f} to {hi:.3f}"
        )
    lines.append(f"median genuine cosine {results['median genuine cosine']:.3f}")
    for fix in FIXES[1:]:
        key = f"{fix}: lift at FAR {strictest}"
        lo, hi = results[f"{key}, 95% interval"]
        lines.append(f"{key}: {results[key]:+.1%} [{lo:+.1%}, {hi:+.1%}]")
    if "culprit reference" in results:
        ref = results["culprit reference"]
        ref = f"{ref['model']} {ref['head']} seed {ref['seed']}"
        if results["culprit overlap"] is None:
            lines.append(f"culprit overlap: none, this run is the reference ({ref})")
        else:
            lines.append(
                f"culprit overlap: {results['culprit overlap']:.1%} of the top "
                f"{results['culprit pairs']} impostor pairs include one of {ref}'s "
                f"{results['culprit reference photos']} culprit photos; by chance, about "
                f"{results['culprit overlap by chance']:.1%}"
            )
    return "\n".join(lines)


def run(cfg: DictConfig) -> dict:
    """Embed with cfg.eval.weights and save the embeddings, or load cfg.eval.embeddings; then
    score them and write the results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.eval.embeddings:
        saved = torch.load(cfg.eval.embeddings, weights_only=True)
    else:
        saved = embed_photos(load_model(cfg).to(device).eval(), cfg, device)
        saved["run"] = trained_with(cfg)  # which run made these, for compare.py
        torch.save(saved, out / f"embeddings_{cfg.eval.split}.pt")
    results = score(saved, cfg, device)
    (out / f"results_{cfg.eval.split}.json").write_text(json.dumps(results, indent=1))
    print(table(results))
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
