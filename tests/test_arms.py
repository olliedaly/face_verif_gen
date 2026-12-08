"""arms.py's comparison on hand-made verdicts, and judge_run on a split other than val."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from face_verif_gen import metrics
from face_verif_gen.arms import change_table
from face_verif_gen.evaluate import EMBEDDING_SETTINGS
from face_verif_gen.fixes import (
    COHORT_RANGE,
    cohort_normalisation,
    cohort_stats,
    unsure_cutoff,
    unsure_direction,
)
from face_verif_gen.slices import judge_run, threshold_at_far
from face_verif_gen.verify import bin_edges, pair_histograms


def test_change_table_fnmr_and_change():
    """40 people, one pair each. Set a holds pairs 0 to 19. The baseline's two runs reject pairs
    0 to 9; the arm's two runs reject pairs 0 to 4 and 0 to 2."""
    people = np.arange(40)
    sets = {"all": np.ones(40, bool), "a": np.arange(40) < 20}
    base = np.zeros((2, 40), bool)
    base[:, :10] = True
    arm = np.zeros((2, 40), bool)
    arm[0, :5] = arm[1, :3] = True
    table = change_table(sets, people, {"base": base, "arm": arm}, n_resamples=200)
    rows = table.set_index(["pairs", "group"])
    assert rows.loc[("a", "base"), "FNMR per run"] == [0.5, 0.5]
    assert rows.loc[("a", "arm"), "FNMR per run"] == [0.25, 0.15]
    assert rows.loc[("a", "arm"), "change"] == pytest.approx(0.2 - 0.5)
    assert rows.loc[("all", "arm"), "change"] == pytest.approx(0.1 - 0.25)
    assert np.isnan(rows.loc[("a", "base"), "change"])
    assert rows.loc[("a", "arm"), "people"] == 20
    low, high = rows.loc[("a", "arm"), "95% interval"]
    assert low < -0.3 < high < 0


def test_change_table_same_runs_change_nothing():
    rng = np.random.default_rng(0)
    people = rng.integers(0, 30, 300)
    rejected = rng.random((3, 300)) < 0.4
    table = change_table(
        {"all": np.ones(300, bool)}, people, {"base": rejected, "copy": rejected}, 100
    )
    row = table.set_index("group").loc["copy"]
    assert row["change"] == 0 and row["95% interval"] == [0, 0]


def fake_saved(seed: int) -> dict:
    """Embeddings as evaluate.py saves them, with val and test each 20 people of 5 photos. The
    ruined photos lie near one direction, and test's photos lean further towards it than val's,
    so val's unsure cut-off flags more than unsure_share of test's photos."""
    torch.manual_seed(seed)
    ruined = F.normalize(torch.randn(32), dim=0)

    def split(n_people: int, lean: float) -> dict:
        labels = torch.arange(n_people).repeat_interleave(5)
        centres = F.normalize(torch.randn(n_people, 32), dim=1)
        noise = 0.9 * torch.randn(len(labels), 32)
        emb = F.normalize(centres[labels] + noise + lean * ruined, dim=1)
        return {"emb": emb, "labels": labels, "paths": [f"p{k}" for k in range(len(labels))]}

    return {
        "settings": {key: CFG.eval[key] for key in EMBEDDING_SETTINGS},
        "train ruined": F.normalize(ruined + 0.1 * torch.randn(50, 32), dim=1),
        "cohort": F.normalize(torch.randn(100, 32), dim=1),
        "val": split(20, 0.0),
        "test": split(20, 0.3),
    }


CFG = OmegaConf.create(
    {
        "eval": {
            **{key: 0 for key in EMBEDDING_SETTINGS},
            "cohort_k": 10,
            "unsure_share": 0.05,
        },
        "gap": {"far": 0.01},
    }
)


def test_judge_run_on_test_uses_vals_threshold_and_cutoff():
    """Test pairs are rejected below the threshold set on val, as evaluate.py's 'val threshold'
    TAR reads it from test's histograms, and flagged by val's unsure cut-off."""
    saved = fake_saved(0)
    judged = judge_run(saved, CFG, torch.device("cpu"), "test")
    val, test = saved["val"], saved["test"]
    mean, sd = cohort_stats(val["emb"], saved["cohort"], 10)
    threshold = threshold_at_far(val["emb"], val["labels"], mean, sd, 0.01)
    assert judged["threshold"] == threshold
    mean, sd = cohort_stats(test["emb"], saved["cohort"], 10)
    genuine, impostor = pair_histograms(
        test["emb"], test["labels"], cohort_normalisation(mean, sd), None, *COHORT_RANGE
    )
    edges = bin_edges(*COHORT_RANGE)
    tar, _ = metrics.rates_at_threshold(edges, edges, threshold, genuine, impostor)
    assert 0 < tar < 1
    assert judged["rejected"].mean() == pytest.approx(1 - tar, abs=1e-9)
    direction = unsure_direction(saved["train ruined"])
    cutoff = unsure_cutoff(val["emb"] @ direction, 0.05)
    unsure = (test["emb"] @ direction >= cutoff).numpy()
    assert unsure.mean() > 2 * 0.05  # val's cut-off, not test's own
    assert judged["paths"] == test["paths"]
    expected = []
    for person in range(20):
        photos = range(person * 5, person * 5 + 5)
        expected += [unsure[a] or unsure[b] for a in photos for b in photos if a < b]
    assert judged["flagged"].tolist() == expected
