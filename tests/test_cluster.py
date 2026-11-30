"""The cluster metrics match brute force on small cases.

mean_impostor_cosine avoids forming pairs, and ui_share and top_impostor_pairs work through the
pairs in chunks; all three are compared with looping over every pair one at a time.
"""

import pytest
import torch
import torch.nn.functional as F

from face_verif_gen.cluster import (
    culprit_overlap,
    mean_impostor_cosine,
    top_impostor_pairs,
    top_pairs,
    ui_share,
    ui_tightness,
)


@pytest.fixture
def photos():
    """20 photos of 5 people, unequal numbers each, in 6 dimensions."""
    torch.manual_seed(0)
    emb = F.normalize(torch.randn(20, 6), dim=1)
    labels = torch.tensor([0] * 7 + [1] * 2 + [2] * 5 + [3] * 1 + [4] * 5)
    return emb, labels


def impostor_pairs(labels):
    n = len(labels)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if labels[i] != labels[j]]


def test_mean_impostor_cosine_matches_brute_force(photos):
    emb, labels = photos
    cosines = [float(emb[i] @ emb[j]) for i, j in impostor_pairs(labels)]
    assert mean_impostor_cosine(emb, labels) == pytest.approx(sum(cosines) / len(cosines))


def test_ui_tightness_when_ruined_photos_coincide(photos):
    # Every ruined photo in one place: every ruined impostor pair has cosine 1.
    emb, labels = photos
    ruined = F.normalize(torch.ones(20, 6), dim=1)
    expected = 1 - mean_impostor_cosine(emb, labels)
    assert ui_tightness(emb, ruined, labels) == pytest.approx(expected)


def test_ui_share_matches_brute_force(photos):
    emb, labels = photos
    unsure = torch.zeros(20, dtype=torch.bool)
    unsure[[3, 11]] = True
    above = [(i, j) for i, j in impostor_pairs(labels) if float(emb[i] @ emb[j]) >= 0.2]
    with_unsure = [(i, j) for i, j in above if unsure[i] or unsure[j]]
    share = ui_share(emb, labels, threshold=0.2, unsure=unsure, chunk=6)
    assert share == pytest.approx(len(with_unsure) / len(above))


def test_top_pairs_match_brute_force(photos):
    emb, labels = photos
    above = [(i, j) for i, j in impostor_pairs(labels) if float(emb[i] @ emb[j]) >= 0.7]
    photos_in = {photo for pair in above for photo in pair}
    # Flag both photos of one pair, one photo of another, and one photo in no pair above the
    # threshold, so that "both flagged" differs from "either flagged", and the flagged photos
    # in the pairs differ from all flagged photos.
    unsure = torch.zeros(20, dtype=torch.bool)
    unsure[[*above[0], above[-1][0], min(set(range(20)) - photos_in)]] = True
    both = [(i, j) for i, j in above if unsure[i] and unsure[j]]
    either = [(i, j) for i, j in above if unsure[i] or unsure[j]]
    flagged_in = sum(bool(unsure[photo]) for photo in photos_in)
    assert len(both) < len(either) and flagged_in < int(unsure.sum())
    cosines = [float(emb[i] @ emb[j]) for i, j in above]
    top = top_pairs(emb, labels, threshold=0.7, unsure=unsure, chunk=6)
    assert top["pairs"] == len(above)
    assert top["photos"] == len(photos_in)
    assert top["photos flagged unsure"] == flagged_in
    assert top["share with both photos unsure"] == pytest.approx(len(both) / len(above))
    assert top["cosines"] == pytest.approx([min(cosines), max(cosines)])


def test_top_pairs_with_none_above_the_threshold(photos):
    emb, labels = photos
    top = top_pairs(emb, labels, threshold=1.5, unsure=torch.zeros(20, dtype=torch.bool))
    assert top["pairs"] == 0
    assert top["photos"] is None
    assert ui_share(emb, labels, threshold=1.5, unsure=torch.zeros(20, dtype=torch.bool)) == 0


def test_top_impostor_pairs_match_brute_force(photos):
    emb, labels = photos
    ranked = sorted(impostor_pairs(labels), key=lambda p: float(emb[p[0]] @ emb[p[1]]))
    i, j = top_impostor_pairs(emb, labels, n_pairs=15, chunk=6)
    assert set(zip(i.tolist(), j.tolist(), strict=True)) == set(ranked[-15:])
    assert len(i) == 15  # no pair twice


def test_culprit_overlap_counts_a_photo_once_for_each_pair_it_is_in():
    # Photo 0 is the reference's and is in two of the four pairs; photo 5, also the
    # reference's, is in none.
    i, j = torch.tensor([0, 0, 1, 2]), torch.tensor([3, 4, 3, 4])
    in_reference = torch.zeros(6, dtype=torch.bool)
    in_reference[[0, 5]] = True
    assert culprit_overlap(i, j, in_reference) == 2 / 4
    in_reference[4] = True  # now also in pairs 2 and 4, but pair 2 already counts
    assert culprit_overlap(i, j, in_reference) == 3 / 4
