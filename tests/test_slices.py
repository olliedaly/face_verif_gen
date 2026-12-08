"""slices.py: its pairs and scores against evaluate.py's, the slices on tags whose answer is known,
and the rule on tables built to pass or fail each of its conditions."""

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from face_verif_gen import metrics
from face_verif_gen.fixes import COHORT_RANGE, cohort_normalisation, cohort_stats
from face_verif_gen.slices import (
    choose,
    pair_scores,
    same_person_pairs,
    slice_pairs,
    slice_table,
    threshold_at_far,
)
from face_verif_gen.verify import bin_edges, pair_histograms

GAP = OmegaConf.create(
    {
        "turn_cuts": [10, 20, 30, 40],
        "sharpness_shares": [5, 10, 25, 50],
        "dark_shares": [5, 10, 25],
        "bright_shares": [75, 90, 95],
    }
)


@pytest.fixture
def photos():
    torch.manual_seed(0)
    labels = torch.arange(30).repeat_interleave(6)  # 30 people, 6 photos each
    centres = F.normalize(torch.randn(30, 64), dim=1)
    emb = F.normalize(centres[labels] + 0.8 * torch.randn(len(labels), 64), dim=1)
    cohort = F.normalize(torch.randn(200, 64), dim=1)
    mean, sd = cohort_stats(emb, cohort, k=20)
    return emb, labels, mean, sd


def test_same_person_pairs_are_every_same_label_pair_once():
    labels = np.array([2, 0, 2, 1, 0, 2])
    i, j = same_person_pairs(labels)
    expected = {(a, b) for a in range(6) for b in range(a + 1, 6) if labels[a] == labels[b]}
    assert sorted(zip(i.tolist(), j.tolist(), strict=True)) == sorted(expected)


def test_pair_scores_are_cohort_normalisations(photos):
    emb, labels, mean, sd = photos
    i, j = (torch.as_tensor(x) for x in same_person_pairs(labels.numpy()))
    rows = torch.arange(len(emb))
    full = cohort_normalisation(mean, sd)(rows, emb @ emb.T)
    torch.testing.assert_close(pair_scores(emb, mean, sd, i, j), full[i, j])


def test_rejections_give_evaluates_fnmr(photos):
    """The share of same-person pairs scoring below the threshold is 1 - TAR, as evaluate.py
    reads it from the histograms."""
    emb, labels, mean, sd = photos
    far = 0.01
    threshold = threshold_at_far(emb, labels, mean, sd, far)
    genuine, impostor = pair_histograms(
        emb, labels, cohort_normalisation(mean, sd), None, *COHORT_RANGE
    )
    edges = bin_edges(*COHORT_RANGE)
    tar, _ = metrics.tar_at_far(edges, edges, far, genuine, impostor)
    i, j = (torch.as_tensor(x) for x in same_person_pairs(labels.numpy()))
    rejected = pair_scores(emb, mean, sd, i, j) < threshold
    assert 0 < tar < 1
    assert rejected.double().mean().item() == pytest.approx(1 - tar, abs=1e-9)


def tags_for(yaw, sharpness, brightness):
    return pd.DataFrame({"yaw": yaw, "sharpness": sharpness, "brightness": brightness})


def test_turn_difference_counts_left_and_right_alike():
    tags = tags_for([-30.0, 30.0, 0.0, 50.0], [1.0, 2.0, 3.0, 4.0], [100.0, 110.0, 120.0, 130.0])
    i, j = np.array([0, 2, 0]), np.array([1, 3, 2])
    turn = slice_pairs(tags, i, j, GAP)["turn difference"].tolist()
    assert turn == [
        "turn difference: under 10°",  # 30 left and 30 right
        "turn difference: 40° and over",  # 0 and 50
        "turn difference: 30° to 40°",  # 30 left and 0
    ]


def test_quality_slices_take_the_worse_photo():
    """Photo 0 is the blurriest, darkest and brightest-but-one of 100: the pair (0, 50) goes by
    photo 0 for sharpness and darkness, and by photo 50 for brightness."""
    sharpness = np.arange(100.0)
    brightness = np.arange(100.0) + 100
    brightness[50] = 1000.0  # the brightest
    tags = tags_for([0.0] * 100, sharpness, brightness)
    sliced = slice_pairs(tags, np.array([0]), np.array([50]), GAP).iloc[0]
    assert sliced["blurrier photo's sharpness"].startswith("blurrier photo's sharpness: under")
    assert sliced["darker photo's brightness"].startswith("darker photo's brightness: under")
    assert sliced["brighter photo's brightness"].endswith("and over")


def test_slice_table_fnmr_rise_and_flagged():
    """Two runs and 40 pairs, each of a different person. Slice a holds pairs 0 to 19, slice b
    pairs 20 to 39. Run 0 rejects every pair in a; run 1 rejects a's first 10. Pairs 0 to 9 are
    flagged."""
    codes = np.repeat([0, 1], 20)
    sliced = pd.DataFrame({"g": pd.Categorical.from_codes(codes, ["g: a", "g: b"])})
    people = np.arange(40)
    rejected = np.zeros((2, 40), bool)
    rejected[0, :20] = rejected[1, :10] = True
    flagged = np.zeros((2, 40), bool)
    flagged[:, :10] = True
    table = slice_table(sliced, people, rejected, flagged, n_resamples=200).set_index("slice")
    assert table.attrs["overall FNMR per run"] == [0.5, 0.25]
    assert table.loc["g: a", "FNMR per run"] == [1.0, 0.5]
    assert table.loc["g: a", "rise per run"] == [0.5, 0.25]
    assert table.loc["g: a", "mean rise"] == pytest.approx(0.375)
    # Without pairs 0 to 9: overall 10/30 and 0; slice a's FNMR 1 and 0.
    assert table.loc["g: a", "mean rise without flagged pairs"] == pytest.approx((2 / 3 + 0) / 2)
    low, high = table.loc["g: a", "95% interval"]
    assert low < 0.375 < high


def row(name, rise_per_run, pairs=1000, people=100, without=None):
    rise = float(np.mean(rise_per_run))
    return {
        "slice": name,
        "pairs": pairs,
        "people": people,
        "rise per run": rise_per_run,
        "mean rise": rise,
        "mean rise without flagged pairs": rise if without is None else without,
    }


@pytest.mark.parametrize(
    "first, reason",
    [
        (row("biggest", [0.5, 0.5, 0.5], pairs=599), "too small"),
        (row("biggest", [0.5, 0.5, 0.5], people=49), "too small"),
        (row("biggest", [0.8, 0.8, -0.01]), "rise not positive for every run"),
        (row("biggest", [0.5, 0.5, 0.5], without=0.24), "mostly unreadable photos"),
    ],
)
def test_the_rule_passes_over_a_slice_that_fails_a_condition(first, reason):
    table = pd.DataFrame([row("small", [0.1, 0.1, 0.1]), first, row("next", [0.3, 0.3, 0.3])])
    chosen, reasons = choose(table, min_pairs=600, min_people=50, max_unsure_drop=0.5)
    assert table.loc[chosen, "slice"] == "next"
    assert reasons == {1: reason}


def test_the_rule_takes_the_largest_mean_rise():
    table = pd.DataFrame([row("small", [0.1, 0.1, 0.1]), row("big", [0.5, 0.5, 0.5], without=0.3)])
    chosen, reasons = choose(table, min_pairs=600, min_people=50, max_unsure_drop=0.5)
    assert table.loc[chosen, "slice"] == "big" and reasons == {}
