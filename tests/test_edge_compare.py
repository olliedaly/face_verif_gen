"""edge_compare.py on hand-made runs: an int8 model identical to fp32 changes nothing, and a
perturbed one is measured as moved."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from face_verif_gen.edge_compare import compare, movement, report
from face_verif_gen.evaluate import EMBEDDING_SETTINGS

FARS = [0.01, 0.001]
BENCHMARKS = ["lfw"]
CFG = OmegaConf.create(
    {
        "eval": {
            **{key: 0 for key in EMBEDDING_SETTINGS},
            "split": "val",
            "cohort_k": 10,
            "unsure_share": 0.05,
            "far_targets": FARS,
            "n_resamples": 50,
        },
        "gap": {"far": None},
        "edge": {"runs": [], "folder": "edge"},
    }
)


def fake_saved(seed: int, noise: float = 0.0) -> dict:
    """Embeddings as evaluate.py saves them for val: 30 people of 5 photos. noise moves every
    embedding, as quantising would; the same seed gives the same photos."""
    torch.manual_seed(seed)
    labels = torch.arange(30).repeat_interleave(5)
    centres = F.normalize(torch.randn(30, 32), dim=1)
    emb = centres[labels] + 0.9 * torch.randn(len(labels), 32)
    ruined = torch.randn(len(labels), 32)
    cohort = torch.randn(100, 32)
    train_ruined = torch.randn(50, 32)
    generator = torch.Generator().manual_seed(1000 + seed)

    def moved(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x + noise * torch.randn(x.shape, generator=generator), dim=1)

    return {
        "settings": {key: CFG.eval[key] for key in EMBEDDING_SETTINGS},
        "train ruined": moved(train_ruined),
        "cohort": moved(cohort),
        "val": {
            "emb": moved(emb),
            "labels": labels,
            "paths": [f"p{k}" for k in range(len(labels))],
            "ruined": moved(ruined),
        },
    }


def write_run(folder, seed: int, noise: float) -> None:
    """A run's fp32 and int8 results, as evaluate.py, benchmarks.py and edge.py write them."""
    for sub, n in (("", 0.0), ("edge", noise)):
        (folder / sub / "eval-val").mkdir(parents=True)
        torch.save(fake_saved(seed, n), folder / sub / "eval-val" / "embeddings_val.pt")
        (folder / sub / "benchmarks").mkdir()
        accuracy = {"lfw": {"accuracy": 0.99 - n}}
        (folder / sub / "benchmarks" / "benchmarks.json").write_text(json.dumps(accuracy))
    timing = {"1 threads": {"median ms": 10.0, "90th percentile ms": 11.0}}
    edge = {
        "cpu": "test CPU",
        "onnxruntime": "0",
        "settings": {"latency_runs": 1},
        "fp32": {"size MB": 96.0, "latency": timing},
        "int8": {"size MB": 24.0, "latency": timing},
    }
    (folder / "edge" / "edge.json").write_text(json.dumps(edge))


def config(runs) -> OmegaConf:
    return OmegaConf.merge(CFG, {"edge": {"runs": [str(r) for r in runs]}})


def test_identical_int8_changes_nothing(tmp_path):
    runs = [tmp_path / f"seed{s}" for s in range(2)]
    for seed, run in enumerate(runs):
        write_run(run, seed, noise=0.0)
    results = compare(config(runs), torch.device("cpu"))
    for far in FARS:
        fp32, int8 = results["FNMR"][f"{far:g}"]
        assert int8["FNMR per run"] == fp32["FNMR per run"]
        assert int8["change"] == 0 and int8["95% interval"] == [0, 0]
        # fp32's threshold on identical embeddings lets through what it let through for fp32:
        # the target, to within the one pair a bin edge can add.
        for reached in results["int8 FAR at fp32 threshold"][f"{far:g}"]:
            assert reached == pytest.approx(far, rel=0.2)
    for per_run in results["movement"].values():
        assert all(m["lowest"] == pytest.approx(1, abs=1e-6) for m in per_run)
    report(results, BENCHMARKS)


def test_perturbed_int8_moves(tmp_path):
    runs = [tmp_path / "seed0"]
    write_run(runs[0], 0, noise=0.3)
    results = compare(config(runs), torch.device("cpu"))
    clean = results["movement"]["scored photos"][0]
    assert 0.5 < clean["lowest"] < clean["1st percentile"] < clean["median"] < 1
    assert any(row["change"] != 0 for rows in results["FNMR"].values() for row in rows[1:])
    text = report(results, BENCHMARKS)
    assert "| int8 | 69.00 [69.00, 69.00]% |" in text


def test_different_photos_refused(tmp_path):
    run = tmp_path / "seed0"
    write_run(run, 0, noise=0.0)
    saved = torch.load(run / "edge" / "eval-val" / "embeddings_val.pt", weights_only=True)
    saved["val"]["paths"][0] = "another photo"
    torch.save(saved, run / "edge" / "eval-val" / "embeddings_val.pt")
    with pytest.raises(SystemExit, match="different photos"):
        compare(config([run]), torch.device("cpu"))


def test_movement():
    a = F.normalize(torch.randn(100, 8), dim=1)
    assert movement(a, a)["median"] == pytest.approx(1)
    b = a.clone()
    b[0] = -a[0]
    assert movement(a, b)["lowest"] == pytest.approx(-1)
    assert np.isclose(movement(a, b)["median"], 1)
