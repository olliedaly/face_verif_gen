"""blurred_pair.py's answers, counting and report, on made-up scores and embeddings."""

import pytest
import torch
import torch.nn.functional as F

from face_verif_gen.blurred_pair import accepted_share, report, verdict
from face_verif_gen.nasa_photos import pair_scores


@pytest.mark.parametrize(
    ("score", "same", "expected"),
    [
        (0.75, True, ("below", "rejected", False)),
        (0.86, False, ("above", "accepted", False)),
        (0.81, True, ("above", "accepted", True)),  # a score at the threshold is accepted
        (0.10, False, ("below", "rejected", True)),
    ],
)
def test_verdict(score, same, expected):
    assert verdict(score, 0.81, same) == expected


@pytest.mark.parametrize(("fix", "threshold"), [("as is", 0.2), ("cohort normalisation", 0.5)])
def test_accepted_share_counts_different_person_pairs_only(fix, threshold):
    torch.manual_seed(0)
    emb, cohort = (F.normalize(torch.randn(n, 6), dim=1) for n in (12, 40))
    labels = torch.arange(12) // 3
    scores = pair_scores(emb, cohort, fix, 10)
    pairs = [(i, j) for i in range(12) for j in range(i + 1, 12) if labels[i] != labels[j]]
    expected = sum(float(scores[i, j]) >= threshold for i, j in pairs) / len(pairs)
    assert 0 < expected < 1
    assert accepted_share(emb, labels, cohort, fix, threshold, 10) == pytest.approx(expected)


def test_report_marks_accepted_pairs():
    def scores(threshold, clear, blurred, share):
        return {
            "threshold": threshold,
            "same person, clear": clear,
            "different people, by blur": {"0": 0.0, "4": blurred},
            "blurred val, share accepted": share,
        }

    run = {
        "head": "arcface",
        "seed": 0,
        "as is": scores(0.81, 0.75, 0.86, 0.5),
        "cohort normalisation": scores(5.4, 14.0, 1.4, 0.001),
    }
    text = report([run])
    assert "| arcface, 0 | As trained | 0.81 | 0.75 | 0.00 | **0.86** |" in text
    assert "| arcface, 0 | With cohort normalisation | 5.40 | **14.00** | 0.00 | 1.40 |" in text
    assert "| arcface, 0 | 50.000% | 0.100% |" in text
