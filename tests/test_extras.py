"""extras.py's pieces against working them out by hand or by brute force on small cases."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from face_verif_gen.extras import FAR_GRID, curve, error_counts, identification
from face_verif_gen.verify import bin_edges, pair_histograms, pick_faces


def test_curve_steps_at_each_far_the_bins_allow():
    # 4 genuine and 10 impostor pairs in bins starting at 0, 0.25, 0.5, 0.75. Accepting from
    # 0.75 up: FAR 0, TAR 2/4; from 0.5: FAR 1/10, TAR 3/4; from 0.25: FAR 4/10, TAR 1.
    edges = np.array([0.0, 0.25, 0.5, 0.75])
    genuine = np.array([0.0, 1, 1, 2])
    impostor = np.array([6.0, 3, 1, 0])
    tar = curve(genuine, impostor, edges)
    expected = np.where(FAR_GRID < 0.1, 0.5, np.where(FAR_GRID < 0.4, 0.75, 1.0))
    np.testing.assert_array_equal(tar, expected)


@pytest.fixture
def photos():
    """40 photos of 8 people, 5 each, in 8 dimensions: each person's photos near their own
    centre, so most but not all searches find the right person first."""
    torch.manual_seed(0)
    centres = torch.randn(8, 8)
    labels = torch.arange(8).repeat_interleave(5)
    emb = F.normalize(centres[labels] + 1.2 * torch.randn(40, 8), dim=1)
    return emb, labels


def test_identification_matches_brute_force(photos):
    emb, labels = photos
    cmc = identification(emb, labels, seed=0, max_rank=8, chunk=7)

    enrolled = pick_faces(labels.numpy(), 1, 0)
    ranks = []
    for i in range(40):
        if i in enrolled:
            continue
        own = float(emb[i] @ emb[enrolled[labels[enrolled] == labels[i]][0]])
        ranks.append(1 + sum(float(emb[i] @ emb[e]) > own for e in enrolled))
    expected = [np.mean(np.array(ranks) <= k) for k in range(1, 9)]
    np.testing.assert_allclose(cmc, expected)
    assert 0 < cmc[0] < 1  # the case isn't trivial
    assert cmc[-1] == 1  # with 8 people enrolled, everyone is within rank 8


def brute_force_errors(emb, labels, threshold):
    above, photos, people, rejected = 0, set(), set(), 0
    for i in range(len(emb)):
        for j in range(i + 1, len(emb)):
            c = float(emb[i] @ emb[j])
            if labels[i] != labels[j] and c >= threshold:
                above += 1
                photos |= {i, j}
                people |= {int(labels[i]), int(labels[j])}
            if labels[i] == labels[j] and c < threshold:
                rejected += 1
    return {
        "false accepts": above,
        "photos": len(photos),
        "people": len(people),
        "false rejects": rejected,
    }


def test_error_counts_match_brute_force(photos):
    emb, labels = photos
    edges = bin_edges()
    genuine, _ = pair_histograms(emb, labels)
    cos = emb @ emb.T
    later = torch.ones_like(cos, dtype=torch.bool).triu(1)
    impostor_cos = cos[later & (labels[:, None] != labels[None])].sort().values
    genuine_cos = cos[later & (labels[:, None] == labels[None])].sort().values
    # Thresholds on bin edges, as val's are: one where only a few photos falsely match, and one
    # at the start of the bin holding a genuine pair, which must count as accepted.
    strict = float(edges[np.searchsorted(edges, float(impostor_cos[-3]), side="right") - 1])
    middle = float(
        edges[np.searchsorted(edges, float(genuine_cos[len(genuine_cos) // 2]), side="right") - 1]
    )
    for threshold in (strict, middle):
        counts = error_counts(emb, labels, genuine, edges, threshold)
        assert counts == brute_force_errors(emb, labels, threshold)
    assert 0 < error_counts(emb, labels, genuine, edges, strict)["people"] < 8
    assert 0 < error_counts(emb, labels, genuine, edges, middle)["false rejects"]
