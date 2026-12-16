"""nasa_photos.py's scoring and counting, on made-up embeddings and scores."""

import numpy as np
import torch
import torch.nn.functional as F

from face_verif_gen.nasa_photos import FARS, PHOTOS, STAGES, accepted, pair_scores, report


def test_pair_scores_match_the_formula():
    torch.manual_seed(0)
    emb, cohort = (F.normalize(torch.randn(n, 8), dim=1) for n in (5, 40))
    torch.testing.assert_close(pair_scores(emb, cohort, "as is", 10), emb @ emb.T)
    scores = pair_scores(emb, cohort, "cohort normalisation", 10)
    top = [(emb[i] @ cohort.T).sort(descending=True).values[:10] for i in (1, 3)]
    expected = sum((emb[1] @ emb[3] - t.mean()) / t.std() for t in top) / 2
    torch.testing.assert_close(scores[1, 3], expected)


def test_report_counts_each_pair_once_by_person_and_turn():
    # Two photos of one person, turned 10 degrees left and 40 right: 30 apart, left and right
    # alike. One photo of the other. Only the same-person pair passes, and only in the first run.
    first, second = PHOTOS
    people, names = [first, first, second], ["a.jpg", "b.jpg", "c.jpg"]
    scores = [[1.0, 0.9, 0.1], [0.9, 1.0, 0.1], [0.1, 0.1, 1.0]]
    runs = [{"scores": scores, "thresholds": dict.fromkeys(FARS, at)} for at in (0.5, 0.95)]
    assert accepted(runs, FARS[0])[:, 0, 1].tolist() == [True, False]
    text = report(people, names, np.array([-10.0, 40.0, 0.0]), {STAGES[0][0]: runs})
    assert "| Same person, all pairs | 1 | 1, 0 |" in text
    assert "| Same person, head turns 20° to 40° apart | 1 | 1, 0 |" in text
    assert "| Same person, head turns 40° or more apart | 0 | 0, 0 |" in text
    assert "| Different people | 2 | 0, 0 |" in text
