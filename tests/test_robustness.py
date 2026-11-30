"""robustness.py's degradations and pair counting, against brute force and known cases."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from face_verif_gen import metrics
from face_verif_gen.fixes import GREY
from face_verif_gen.robustness import (
    cross_histograms,
    degrade,
    degrade_in_batches,
    downscale,
    jpeg,
    occlude,
)
from face_verif_gen.verify import bin_edges, pair_histograms


@pytest.fixture
def images():
    torch.manual_seed(0)
    # Values below GREY, so a grey pixel can only come from the square.
    return torch.randint(0, GREY, (6, 3, 112, 112), dtype=torch.uint8)


def test_each_square_covers_side_squared_pixels_and_lands_the_same_each_time(images):
    covered = degrade(images, "occlude", 40, seed=3)
    grey = (covered == GREY).all(1)  # (6, 112, 112): pixels grey in every channel
    assert grey.sum((1, 2)).tolist() == [40 * 40] * 6
    assert torch.equal(covered, degrade(images, "occlude", 40, seed=3))
    assert (degrade(images, "occlude", 112, seed=3) == GREY).all()  # a square the photo's size
    assert not torch.equal(covered, degrade(images, "occlude", 40, seed=4))
    assert torch.equal(
        covered[~grey[:, None].expand_as(covered)], images[~grey[:, None].expand_as(images)]
    )


def test_mild_settings_barely_change_a_photo(images):
    smooth = degrade(images, "blur", 3, seed=0)  # a smooth image, which JPEG and resizing keep
    assert torch.equal(downscale(smooth, 112), smooth)  # shrinking to its own size: no change
    assert (jpeg(smooth, 95).int() - smooth.int()).abs().float().mean() < 2
    assert (degrade(images, "blur", 1, seed=0).int() - images.int()).abs().float().mean() > 10


def test_harsher_settings_lose_more_detail(images):
    def detail(x):  # mean squared difference between neighbouring pixels
        return (x[..., 1:].float() - x[..., :-1].float()).pow(2).mean()

    assert detail(degrade(images, "blur", 4, 0)) < detail(degrade(images, "blur", 1, 0))
    assert detail(downscale(images, 16)) < detail(downscale(images, 56))
    assert detail(jpeg(images, 5)) < detail(jpeg(images, 50))
    assert (
        occlude(images, 80, torch.Generator().manual_seed(0)).eq(GREY).sum()
        > occlude(images, 20, torch.Generator().manual_seed(0)).eq(GREY).sum()
    )


def test_cross_histograms_match_brute_force():
    torch.manual_seed(0)
    labels = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3])
    clean = F.normalize(torch.randn(9, 5), dim=1)
    degraded = F.normalize(torch.randn(9, 5), dim=1)
    # 5 bins, so the lowest, from -1 to -0.6, holds pairs too.
    genuine, impostor = cross_histograms(clean, degraded, labels, bins=5, chunk=4)
    expected_g, expected_i = np.zeros(5), np.zeros(5)
    for i in range(9):
        for j in range(9):
            if i != j:
                b = min(int((float(clean[i] @ degraded[j]) + 1) / 2 * 5), 4)
                (expected_g if labels[i] == labels[j] else expected_i)[b] += 1
    np.testing.assert_array_equal(genuine, expected_g)
    np.testing.assert_array_equal(impostor, expected_i)
    assert expected_g[0] + expected_i[0] > 0  # the lowest bin is used


def test_clean_against_clean_gives_the_ordinary_tar_at_far():
    # Each pair counted both ways round doubles every count, which leaves the rates unchanged.
    torch.manual_seed(1)
    labels = torch.arange(30).repeat_interleave(6)
    emb = F.normalize(torch.randn(30, 16)[labels] + 0.8 * torch.randn(180, 16), dim=1)
    edges = bin_edges()
    both_ways = cross_histograms(emb, emb, labels)
    once = pair_histograms(emb, labels)
    np.testing.assert_array_equal(both_ways[0], 2 * once[0])
    np.testing.assert_array_equal(both_ways[1], 2 * once[1])
    assert metrics.tar_at_far(edges, edges, 1e-2, *both_ways) == metrics.tar_at_far(
        edges, edges, 1e-2, *once
    )


@pytest.mark.parametrize(
    "kind, level", [("blur", 2), ("downscale", 24), ("jpeg", 20), ("occlude", 40)]
)
def test_degrading_in_batches_matches_one_call(images, kind, level):
    batched = degrade_in_batches(images, kind, level, seed=5, device=torch.device("cpu"), batch=4)
    assert torch.equal(batched, degrade(images, kind, level, seed=5))
