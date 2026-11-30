import hashlib
import os
import signal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import wandb
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from face_verif_gen import compare, evaluate, train
from face_verif_gen.model import DINOv2Face, IResNet
from face_verif_gen.prepare_data import build_manifest

CONFIGS = (Path(__file__).parents[1] / "configs").resolve()
# Every option of every config group, e.g. ("head", "arcface"), read from disk so a new
# config file is tested without anyone editing this list.
OPTIONS = sorted((p.parent.name, p.stem) for p in CONFIGS.glob("*/*.yaml"))


def load_config(overrides: list[str]):
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return compose("config", overrides=overrides)


@pytest.mark.parametrize(("group", "option"), OPTIONS, ids=[f"{g}={o}" for g, o in OPTIONS])
def test_every_config_composes(group, option):
    cfg = load_config([f"{group}={option}"])
    OmegaConf.to_container(cfg, resolve=True)  # raises if any ${...} reference is broken
    # A run launched as head=softmax must not train whatever softmax.yaml's name says instead.
    # (An experiment's settings go to the top level, so there is no cfg.experiment.)
    if group in cfg and "name" in cfg[group]:
        assert cfg[group].name == option


def test_an_m5_run_and_its_multirun_job_share_one_folder():
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        overrides = ["experiment=m5", "head=softmax", "seed=2"]
        cfg = compose("config", overrides=overrides, return_hydra_config=True)
    assert cfg.out_dir == "outputs/m5/iresnet18-softmax-seed2"
    assert f"{cfg.hydra.sweep.dir}/{cfg.hydra.sweep.subdir}" == cfg.out_dir


def test_dirty_tree_is_refused(monkeypatch):
    # Patch the name train.py looks up, not the original in run_meta.
    monkeypatch.setattr(train, "run_metadata", lambda manifest_path: {"git_dirty": True})
    cfg = load_config(["wandb.mode=disabled"])
    with pytest.raises(SystemExit, match="Uncommitted changes"):
        train.run(cfg)


def test_dirty_tree_runs_when_allowed(monkeypatch):
    cfg = load_config(["wandb.mode=disabled", "allow_dirty=true"])
    # The pinned hash, so the manifest check passes and only the dirty tree is tested.
    meta = {"git_dirty": True, "manifest_sha256": cfg.data.manifest_sha256}
    monkeypatch.setattr(train, "run_metadata", lambda manifest_path: meta)
    train.check_inputs(cfg)  # not run(): that would go on to train on CASIA


def fake_run(sha256: str):
    """Stands in for a W&B run whose use_artifact returns an artifact recording this hash."""
    artifact = SimpleNamespace(metadata={"sha256": sha256})
    return SimpleNamespace(use_artifact=lambda _: artifact)


def test_matching_artifact_is_linked():
    train.link_manifest(fake_run("abc"), "casia-manifest:v0", sha256="abc")


def test_artifact_of_other_data_is_refused():
    with pytest.raises(SystemExit, match="not the local manifest"):
        train.link_manifest(fake_run("abc"), "casia-manifest:v0", sha256="def")


@pytest.fixture
def fake_manifest(tmp_path):
    manifest = tmp_path / "manifest.parquet"
    manifest.write_bytes(b"fake")
    return manifest


def test_wrong_manifest_is_refused(fake_manifest):
    cfg = load_config(["wandb.mode=disabled", "allow_dirty=true", f"data.manifest={fake_manifest}"])
    with pytest.raises(SystemExit, match="config pins"):
        train.run(cfg)


def test_new_manifest_is_accepted_once_pinned(fake_manifest):
    sha256 = hashlib.sha256(b"fake").hexdigest()  # pin the fake file, as a data change would
    cfg = load_config(
        [
            "wandb.mode=disabled",
            "allow_dirty=true",
            f"data.manifest={fake_manifest}",
            f"data.manifest_sha256={sha256}",
        ]
    )
    train.check_inputs(cfg)


@pytest.fixture
def tiny_casia(tmp_path):
    """Images, split file and manifest as prepare_data.py lays them out: 2 training people with
    6 photos each, and 6 val and 6 test people with 3 each. Random pixels."""
    rng = np.random.default_rng(0)
    split = {0: "train", 1: "train"} | dict.fromkeys(range(2, 8), "val")
    split |= dict.fromkeys(range(8, 14), "test")
    n = 0
    for identity, which in split.items():
        folder = tmp_path / "casia" / f"{identity:05d}"
        folder.mkdir(parents=True)
        for _ in range(6 if which == "train" else 3):
            pixels = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{n:06d}.png")
            n += 1
    rows = sorted(split.items())
    pd.DataFrame(rows, columns=["identity", "split"]).to_csv(tmp_path / "split.csv", index=False)
    build_manifest(tmp_path / "casia", split).to_parquet(tmp_path / "manifest.parquet", index=False)
    return tmp_path


@pytest.fixture
def cpu_only(monkeypatch):
    """Train and evaluate on the CPU even where there is a GPU, as CI does. There every op is
    deterministic, and dropout and the flips draw from the same generator as the DataLoader."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def tiny_run(tiny_casia: Path, run_dir: Path, *overrides: str):
    """The config of a CPU run on tiny_casia, with W&B off, writing to run_dir."""
    manifest = tiny_casia / "manifest.parquet"
    return load_config(
        [
            "wandb.mode=disabled",
            "allow_dirty=true",
            f"out_dir={run_dir}",
            f"data.root={tiny_casia / 'casia'}",
            f"data.manifest={manifest}",
            f"data.manifest_sha256={hashlib.sha256(manifest.read_bytes()).hexdigest()}",
            f"data.split_file={tiny_casia / 'split.csv'}",
            "data.array=null",
            "train.batch_size=4",  # 12 photos: 3 steps an epoch
            "train.num_workers=0",
            "eval.num_workers=0",
            "eval.probe_size=6",
            *overrides,
        ]
    )


def test_train_then_evaluate(tiny_casia, cpu_only, capsys, monkeypatch):
    """T14: a 3-step run of train, its checkpoint, evaluate and the results table, on the CPU."""
    # A model trained 3 steps on random pixels, scored against a cohort of 4, can give cohort
    # scores in the hundreds, past the range a trained model's fit in, depending on how those 3
    # steps went. This test checks the pieces connect, so it lets any score through.
    monkeypatch.setattr(evaluate, "COHORT_RANGE", (-1e6, 1e6))
    run_dir = tiny_casia / "run"
    cfg = tiny_run(
        tiny_casia,
        run_dir,
        "train.epochs=1",
        "eval.cohort_k=2",  # of a cohort of 4
        "eval.n_resamples=5",
        f"eval.weights={run_dir / 'checkpoint.pt'}",
    )
    train.run(cfg)
    results = evaluate.run(cfg)
    assert (run_dir / "results_val.json").exists()
    for fix in evaluate.FIXES:
        for far in cfg.eval.far_targets:
            assert 0 <= results[f"{fix}: TAR at FAR {far:g}"] <= 1
    out = capsys.readouterr().out
    assert "| as is |" in out
    assert "median genuine cosine" in out

    # The saved embeddings rebuild every number without the model or the images.
    again = cfg.copy()
    again.eval.weights = None
    again.eval.embeddings = str(run_dir / "embeddings_val.pt")
    again.out_dir = str(tiny_casia / "scored again")
    again.data.root = again.data.manifest = again.data.split_file = "gone"
    assert evaluate.run(again) == results

    # compare.py rebuilds the same numbers from the saved file, for each run it is given.
    saved = torch.load(run_dir / "embeddings_val.pt", weights_only=True)
    assert saved["run"] == {"model": "iresnet18", "head": "arcface", "seed": 0}
    for seed in (0, 1):
        (tiny_casia / f"seed {seed}" / "eval-val").mkdir(parents=True)
        saved["run"]["seed"] = seed
        torch.save(saved, tiny_casia / f"seed {seed}" / "eval-val" / "embeddings_val.pt")
    both = again.copy()
    both.compare.runs = [str(tiny_casia / f"seed {seed}") for seed in (0, 1)]
    both.compare.culprit_reference = None  # M5's own reference isn't in the tiny data
    both.out_dir = str(tiny_casia / "compared")
    numbers = compare.run(both)
    assert [run["seed"] for run in numbers["runs"]] == [0, 1]
    for run in numbers["runs"]:
        label = {"model": "iresnet18", "head": "arcface", "seed": run["seed"]}
        assert run["results"] == results | {"run": label}
    assert (tiny_casia / "compared" / "compare_val.md").exists()

    # With seed 0's results as the culprit reference, seed 0 gets no culprit overlap, and seed
    # 1, the same embeddings, has every top impostor pair made of the reference's photos.
    both.compare.culprit_reference = str(run_dir / "results_val.json")
    numbers = compare.run(both)
    seed0, seed1 = (run["results"] for run in numbers["runs"])
    assert seed0["culprit overlap"] is None
    assert seed1["culprit overlap"] == 1.0
    assert seed1["culprit reference photos"] == len(results["culprit photos"])
    markdown = (tiny_casia / "compared" / "compare_val.md").read_text()
    assert "Culprit overlap: the share of a run's top" in markdown
    assert next(line for line in markdown.splitlines() if "ArcFace, seed 0 |" in line).endswith(
        "| – |"
    )


@pytest.mark.parametrize(
    ("args", "seed"), [({"head": "softmax", "seed": 1}, 1), ({"head": "softmax"}, 0)]
)
def test_a_dinov2_checkpoint_from_i_use_arc_btw_loads(tiny_casia, cpu_only, args, seed):
    """i_use_arc_btw's checkpoints hold "embedder", "head", "args" and "epoch". Those from before
    M5 have no seed in args: it was always 0. Only loading and embedding are DINOv2's own: scoring
    is the same for every model. (A random DINOv2 gives nearly the same embedding to every photo,
    which scoring can't divide by.)"""
    torch.manual_seed(0)
    weights = tiny_casia / "checkpoint.pt"
    embedder = DINOv2Face().state_dict()
    torch.save({"embedder": embedder, "head": {}, "args": args, "epoch": 9}, weights)
    cfg = tiny_run(tiny_casia, tiny_casia / "eval", f"eval.weights={weights}")
    model = evaluate.load_model(cfg).eval()
    assert isinstance(model, DINOv2Face) and same(model.state_dict(), embedder)
    assert evaluate.trained_with(cfg) == {"model": "dinov2", "head": "softmax", "seed": seed}
    saved = evaluate.embed_photos(model, cfg, torch.device("cpu"))
    assert saved["val"]["emb"].shape[1] == DINOv2Face.embedding_dim


def test_embeddings_made_with_other_settings_are_refused(tiny_casia, cpu_only):
    cfg = tiny_run(tiny_casia, tiny_casia / "run", "eval.cohort_k=2")
    saved = evaluate.embed_photos(IResNet().eval(), cfg, torch.device("cpu"))
    cfg.eval.face_seed = 1
    with pytest.raises(SystemExit, match="face_seed differ"):
        evaluate.score(saved, cfg, torch.device("cpu"))


def same(a, b) -> bool:
    """Whether two checkpoint entries are equal all the way down, tensors bit for bit."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def test_stopped_and_resumed_run_matches_one_run(tiny_casia, cpu_only, monkeypatch):
    """T12: a run stopped part-way through an epoch, as by Ctrl+C or kill, then resumed, ends
    exactly where one uninterrupted run does: weights, momentum, schedule, random state and
    position. On the CPU every op here is deterministic, so any difference is a bug.

    Why: each piece left out of a checkpoint still resumes without an error. Momentum restarted
    at 0, the schedule back at warmup, a different shuffle or other dropout masks each just make
    the resumed run a slightly different run, which no loss curve would show.
    """
    epochs = "train.epochs=3"  # 9 steps, evaluated between epochs
    train.run(tiny_run(tiny_casia, tiny_casia / "straight", epochs))

    real_step = train.train_step
    steps = 0

    def step_then_kill(*args):
        nonlocal steps
        loss = real_step(*args)
        steps += 1
        if steps == 4:  # epoch 1, batch 0: part-way through an epoch
            os.kill(os.getpid(), signal.SIGTERM)  # what kill sends; run() stops after the step
        return loss

    monkeypatch.setattr(train, "train_step", step_then_kill)
    stopped = tiny_casia / "stopped"
    train.run(tiny_run(tiny_casia, stopped, epochs))
    saved = torch.load(stopped / "checkpoint.pt")
    assert (saved["epoch"], saved["batch"]) == (1, 1)
    assert not (stopped / "model.pt").exists()  # written only when every epoch is done
    monkeypatch.setattr(train, "train_step", real_step)
    train.run(tiny_run(tiny_casia, stopped, epochs, "resume=true"))

    one_run = torch.load(tiny_casia / "straight" / "checkpoint.pt")
    resumed = torch.load(stopped / "checkpoint.pt")
    for key in ("model", "head", "optimiser", "scheduler", "random", "epoch", "batch"):
        assert same(one_run[key], resumed[key]), key
    # The resumed run, having finished, wrote the same final weights as the one run.
    weights = [
        torch.load(d / "model.pt", weights_only=True) for d in (stopped, tiny_casia / "straight")
    ]
    assert same(weights[0]["model"], weights[1]["model"])


def test_resume_with_other_settings_is_refused(tiny_casia, cpu_only):
    run_dir = tiny_casia / "run"
    train.run(tiny_run(tiny_casia, run_dir, "train.epochs=1"))
    with pytest.raises(SystemExit, match="train differ"):
        train.run(tiny_run(tiny_casia, run_dir, "train.epochs=1", "train.lr=0.05", "resume=true"))


class FakeArtifact:
    """Stands in for wandb.Artifact, keeping what was added."""

    def __init__(self, name, type, metadata):
        self.name, self.type, self.metadata, self.files = name, type, metadata, []

    def add_file(self, path):
        self.files.append(path)


class FakeRun:
    """Stands in for a W&B run, keeping what was logged."""

    id = "fake"
    disabled = False

    def __init__(self):
        self.logs, self.artifacts = [], []

    def log(self, data, step):
        self.logs.append((step, data))

    def log_artifact(self, artifact, aliases):
        self.artifacts.append((artifact, aliases))

    def use_artifact(self, name):
        return None  # as when W&B is disabled: link_manifest skips its check

    def finish(self):
        pass


def test_each_epoch_is_scored_and_the_final_model_logged(tiny_casia, cpu_only, monkeypatch):
    wb = FakeRun()
    monkeypatch.setattr(wandb, "init", lambda **kwargs: wb)
    monkeypatch.setattr(wandb, "Artifact", FakeArtifact)
    run_dir = tiny_casia / "run"
    cfg = tiny_run(tiny_casia, run_dir, "train.epochs=2")
    train.run(cfg)

    steps = [step for step, _ in wb.logs]
    assert steps == sorted(steps)  # W&B drops anything logged at an earlier step than the last
    scored = [data for _, data in wb.logs if "val/UI tightness" in data]
    assert [data["epoch"] for data in scored] == [0, 1]
    for data in scored:
        for far in cfg.eval.far_targets:
            assert 0 <= data[f"val/TAR at FAR {far:g}"] <= 1
        assert data["speed/photos per second"] > 0
    # Only the final weights are uploaded, without the head and the optimiser's state.
    logged = [(a.name, a.type, a.files, a.metadata, aliases) for a, aliases in wb.artifacts]
    weights = str(run_dir / "model.pt")
    assert logged == [("model-fake", "model", [weights], {"epochs": 2}, ["epoch-2", "latest"])]
    assert torch.load(weights, weights_only=True).keys() == {"model", "config", "meta"}
