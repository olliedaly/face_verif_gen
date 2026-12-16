"""channel_rounding.py's pieces against values worked out by hand."""

import pytest
import torch

from face_verif_gen.channel_rounding import factors, measure, stored


def test_stored_rounds_to_the_nearest_level_and_clips():
    # Levels 0.5 apart: 0.2 is under half a step, and 8 bits reach from -64 to 63.5.
    x = torch.tensor([0.2, 0.3, -0.8, 100.0, -100.0])
    assert stored(x, 0.5, 8).tolist() == [0, 0.5, -1.0, 63.5, -64.0]


def test_factors_are_what_the_batchnorm_multiplies_by():
    bn = torch.nn.BatchNorm2d(3)
    bn.running_var.copy_(torch.tensor([4.0, 0.25, 1e-6]))
    bn.running_mean.copy_(torch.tensor([1.0, 2.0, 3.0]))
    bn.weight.data = torch.tensor([1.0, 3.0, 0.5])
    bn.bias.data = torch.tensor([0.1, 0.2, 0.3])
    bn.eval()
    x = torch.zeros(1, 3, 2, 2)
    moved = bn(x + 1) - bn(x)  # a shift of 1 in the input shifts the output by the factor
    torch.testing.assert_close(moved[0, :, 0, 0].detach(), factors(bn), rtol=1e-3, atol=1e-3)


def test_measure_finds_the_channel_whose_rounding_error_is_amplified_most():
    # Channel 0 always loses 0.1 x factor 10 = 1; channel 1 always loses 0.2 x factor 1 = 0.2.
    x = torch.stack([torch.full((2, 3, 3), 0.1), torch.full((2, 3, 3), 1.2)], dim=1)
    result = measure(x, torch.tensor([10.0, 1.0]), {8: 1.0, 16: 0.1})
    assert result["worst channel"] == 0
    first, second = result["channels"]
    assert first["share of the 8-bit squared error"] == pytest.approx(1 / 1.04)
    assert first["share of values stored as 0 in 8 bits"] == 1
    assert second["share of values stored as 0 in 8 bits"] == 0
    assert result["16-bit mean squared error in body.0.bn1's output"] == pytest.approx(0, abs=1e-9)
