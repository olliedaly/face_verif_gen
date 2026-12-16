"""readme_figures.py's pieces on small cases worked out by hand."""

import numpy as np
import torch

from face_verif_gen.readme_figures import density, unsure_photos


def test_density_merges_bins_and_has_area_one():
    # 8 fine bins over [-1, 1], merged in twos: 4 bins 0.5 wide holding 1, 0, 3 and 4 of 8 pairs.
    x, y = density(np.array([1.0, 0, 0, 0, 2, 1, 0, 4]), width=2)
    np.testing.assert_allclose(x, [-0.75, -0.25, 0.25, 0.75])
    np.testing.assert_allclose(y, [0.25, 0, 0.75, 1.0])
    assert y.sum() * 0.5 == 1


def test_unsure_photos_uses_vals_cutoff():
    # Cosines with the unsure direction. Val's top tenth starts at 0.9, which two of the three test
    # photos reach. A cutoff set on the test photos, 0.982, would flag only one.
    def photos(near):
        near = torch.tensor(near)
        return torch.stack([near, (1 - near**2).sqrt()], dim=1)

    val = photos([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    run = {
        "emb": {"val": val, "test": photos([0.5, 0.95, 0.99])},
        "unsure direction": torch.tensor([1.0, 0.0]),
    }
    assert unsure_photos(run, "test", 0.1).tolist() == [False, True, True]
