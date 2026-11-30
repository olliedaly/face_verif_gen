"""compare.py on made-up results, checked against working the numbers out by hand."""

import pytest
from omegaconf import OmegaConf

from face_verif_gen.compare import combinations, differ_in_one, difference, metrics, report


def test_a_difference_that_counts():
    d = difference([0.1, 0.2, 0.3], [0.5, 0.6, 0.9])
    assert d["mean"] == pytest.approx(2 / 3 - 0.2)  # mean of b minus mean of a
    assert d["smallest"] == pytest.approx(0.5 - 0.3)
    assert d["largest"] == pytest.approx(0.9 - 0.1)
    assert d["largest seed gap"] == pytest.approx(0.9 - 0.5)  # b's, the larger
    assert d["same sign"] and d["counts"]


def test_a_difference_smaller_than_the_seed_gap_does_not_count():
    # Every pairing is positive (the smallest is 0.45 - 0.3), but the mean, 0.417, is below
    # b's seed gap of 0.45.
    d = difference([0.1, 0.2, 0.3], [0.45, 0.5, 0.9])
    assert d["same sign"] and not d["counts"]


def test_a_difference_of_mixed_sign_does_not_count():
    # The mean, 0.317, beats the largest seed gap, 0.3, but one pairing is negative: 0.25 - 0.3.
    d = difference([0.0, 0.0, 0.3], [0.25, 0.5, 0.5])
    assert d["mean"] > d["largest seed gap"]
    assert not d["same sign"] and not d["counts"]


def test_seeds_are_ordered_as_numbers():
    runs = [{"model": "iresnet18", "head": "arcface", "seed": s} for s in (10, 2, 0)]
    group = combinations(runs)[("iresnet18", "arcface")]
    assert [run["seed"] for run in group] == [0, 2, 10]


def test_only_combinations_differing_in_one_thing_are_compared():
    runs = [
        {"model": m, "head": h, "seed": 0}
        for m in ("iresnet18", "dinov2")
        for h in ("arcface", "softmax")
    ]
    assert differ_in_one(combinations(runs)) == [
        (("dinov2", "softmax"), ("dinov2", "arcface")),
        (("dinov2", "softmax"), ("iresnet18", "softmax")),
        (("dinov2", "arcface"), ("iresnet18", "arcface")),
        (("iresnet18", "softmax"), ("iresnet18", "arcface")),
    ]


def fake_runs(ui_shares: dict) -> tuple[list[dict], object]:
    """Runs whose every number is 0.5, except UI share; culprit overlap is left out."""
    cfg = OmegaConf.create(
        {
            "eval": {"split": "val", "far_targets": [1e-3, 1e-4, 1e-5]},
            "compare": {"seeds_needed": 3},
        }
    )
    keys = [key for key, _, _ in metrics(cfg) if key != "culprit overlap"]
    runs = [
        {
            "model": "iresnet18",
            "head": head,
            "seed": seed,
            "results": dict.fromkeys(keys, 0.5) | {"UI share": share},
        }
        for head, shares in ui_shares.items()
        for seed, share in enumerate(shares)
    ]
    return runs, cfg


def test_report_says_which_differences_count():
    runs, cfg = fake_runs({"softmax": [0.02, 0.03, 0.02], "arcface": [0.98, 1.0, 0.99]})
    markdown, numbers = report(runs, cfg)
    lines = markdown.splitlines()
    ui_share = next(line for line in lines if line.startswith("| UI share |"))
    tar = next(line for line in lines if line.startswith("| TAR at FAR 1e-05 |"))
    assert ui_share.endswith("| yes |") and "+96.7 points" in ui_share
    assert tar.endswith("| no |")  # every pairing is 0: no sign
    assert "culprit overlap" not in markdown  # no run has it
    assert list(numbers["comparisons"]) == ["IResNet-18 ArcFace minus IResNet-18 softmax"]


def test_report_with_too_few_seeds_lets_nothing_count():
    runs, cfg = fake_runs({"softmax": [0.02, 0.03], "arcface": [0.98, 1.0, 0.99]})
    markdown, _ = report(runs, cfg)
    assert "- IResNet-18 softmax: seeds [0, 1]" in markdown
    ui_share = next(line for line in markdown.splitlines() if line.startswith("| UI share |"))
    assert ui_share.endswith("| too few seeds |")


def test_a_run_without_a_value_leaves_its_combination_a_seed_short():
    runs, cfg = fake_runs({"softmax": [0.02, 0.03, 0.02], "arcface": [0.98, 1.0, 0.99]})
    runs[0]["results"]["top impostor pairs: photos"] = None  # no pair reached the threshold
    lines = report(runs, cfg)[0].splitlines()

    def line(start: str) -> str:
        return next(line for line in lines if line.startswith(start))

    assert line("| IResNet-18 softmax, seed 0 |").endswith("| – |")  # its last column
    assert line("| IResNet-18 softmax, seed 1 |").endswith("| 0.5 |")
    assert "(2 of 3 seeds)" in line("| IResNet-18 softmax (3 seeds) |")
    assert line("| photos in the top impostor pairs |").endswith("| too few seeds |")
    assert line("| UI share |").endswith("| yes |")  # other metrics still count
