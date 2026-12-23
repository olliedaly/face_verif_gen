"""bfw_same_far.py: the photo sets, each group's FNMR at thresholds of its own, and the rule for a
difference between groups. Photos and embeddings are made up."""

import json
from pathlib import Path

import numpy as np
import pytest
import test_bfw
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from face_verif_gen import bfw, bfw_same_far
from face_verif_gen.bfw_same_far import FIXES, SUBSETS
from face_verif_gen.pipeline import TEMPLATE
from face_verif_gen.robustness import blur
from face_verif_gen.verify import cosine

small_bfw = test_bfw.small_bfw  # the fixture
CLEAR, ALL = bfw.SETS


def noisy_photos(n, seed=0):
    return torch.randint(0, 256, (n, 3, 112, 112), generator=torch.manual_seed(seed)).byte()


def test_blurriness_is_the_share_of_change_left_by_a_second_blur():
    photo = blur(noisy_photos(1), 1.5)
    grey = np.tensordot([0.299, 0.587, 0.114], photo[0].double().numpy(), 1)[16:96, 16:96]
    left = []
    for lines in (grey.T, grey):  # each column, then each row
        change = removed = 0.0
        for line in lines:
            # Near an end, the strip of 9 pixels has only those that are in the photo.
            again = np.array([line[max(k - 4, 0) : k + 5].mean() for k in range(80)])
            before, after = np.abs(np.diff(line)), np.abs(np.diff(again))
            change += before.sum()
            removed += np.maximum(before - after, 0).sum()
        left.append(1 - removed / change)
    assert abs(left[0] - left[1]) > 1e-4
    assert float(bfw_same_far.blurriness(photo)) == pytest.approx(max(left), abs=1e-5)


def test_blurriness_rises_with_blur_in_either_direction_and_ignores_the_edges():
    photos = noisy_photos(3)
    found = [bfw_same_far.blurriness(blur(photos, s) if s else photos) for s in (0, 1, 2, 4)]
    assert (torch.stack(found).diff(dim=0) > 0.02).all()
    for size in ((1, 15), (15, 1)):  # blurred along one direction only
        pad = (size[0] // 2, size[1] // 2)
        once = F.avg_pool2d(photos.float(), size, 1, pad).byte()
        assert (bfw_same_far.blurriness(once) > found[0] + 0.1).all()
    cut = photos.clone()
    cut[..., :16, :], cut[..., 96:] = 0, 0  # as aligning leaves the corners
    assert torch.equal(bfw_same_far.blurriness(cut), found[0])
    flat = bfw_same_far.blurriness(torch.full((1, 3, 112, 112), 9, dtype=torch.uint8))
    assert flat.item() == 1  # no change to lose


def test_enlarged_faces_span_fewer_pixels_than_the_template():
    turn = np.array([[0.8, -0.6], [0.6, 0.8]])
    sizes = (0.5, 0.98, 1.02, 3)
    points = np.stack([TEMPLATE @ turn.T * size + 40 for size in sizes])
    assert bfw_same_far.enlarged(points).tolist() == [True, True, False, False]


def test_identified_photos_match_half_of_their_persons_others():
    # Photos at these angles. Two match if they are at most 60 degrees apart: a cosine of 0.5.
    angles = torch.tensor([0, 10, 50, 100, 130, 0, 90, 0]).deg2rad()
    person = torch.tensor([0, 0, 0, 0, 0, 1, 1, 2])
    emb = torch.stack([angles.cos(), angles.sin()], 1)
    found = bfw_same_far.identified(emb, person, 0.4999)
    # Person 0's photos match 2, 2, 3, 2 and 1 of the 4 others, and person 1's two don't match.
    # Person 2 has one photo, which matches other people's.
    assert found.tolist() == [True, True, True, True, False, False, False, False]


def fnmr_by_hand(scores, person, weights, far):
    """The FNMR at the lowest threshold with a FAR of at most far, trying each pair's score."""
    i, j = np.triu_indices(len(person), 1)
    s, a, b = scores[i, j], person[i], person[j]
    same = a == b
    times = np.where(same, weights[a], weights[a] * weights[b])
    allowed = far * times[~same].sum()
    too_low = [x for x in np.unique(s) if times[~same & (s >= x)].sum() > allowed]
    return times[same & (s <= max(too_low, default=-np.inf))].sum() / times[same].sum()


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("fix", FIXES)
def test_fnmr_at_own_thresholds_matches_a_count_by_hand(fix, rounded):
    emb, person, saved, _ = test_bfw.made_up_run(n_people=12, n_photos=5)
    fixed = bfw.scorer(fix, emb, saved, {}, k=10)

    def score(rows, cosines):  # rounded, many pairs score exactly the same
        return fixed(rows, cosines).mul(10).round().div(10) if rounded else fixed(rows, cosines)

    alone = 12 * F.one_hot(torch.tensor([3]), 12)  # no pairs of different people, so none to reject
    weights = torch.cat([torch.ones(1, 12), bfw.resamples(12, 6, seed=1), alone])
    fars = [0.2, 0.05, 0.004]
    found = bfw_same_far.fnmr_at_own_thresholds(emb, person, score, weights, fars, batch=3)
    assert found.shape == (8, 3)
    scores = score(torch.arange(len(emb)), emb @ emb.T).numpy()
    for r, w in enumerate(weights.numpy()):
        for f, far in enumerate(fars):
            expected = fnmr_by_hand(scores, person.numpy(), w, far)
            assert float(found[r, f]) == pytest.approx(expected, abs=1e-12)
    assert 0 < found[0, 0] < found[0, 2]  # a stricter FAR rejects more
    assert found[-1].tolist() == [0, 0, 0]


def test_fnmr_at_own_thresholds_needs_only_the_highest_scores():
    # Of 6,903 different-person pairs, the highest-scoring 2,380 are kept.
    emb, person, _, _ = test_bfw.made_up_run(n_people=40, n_photos=3)
    weights = torch.cat([torch.ones(1, 40), bfw.resamples(40, 1, seed=1)])
    found = bfw_same_far.fnmr_at_own_thresholds(emb, person, cosine, weights, [0.1, 0.01])
    scores = cosine(None, emb @ emb.T).numpy()
    for r, w in enumerate(weights.numpy()):
        for f, far in enumerate((0.1, 0.01)):
            expected = fnmr_by_hand(scores, person.numpy(), w, far)
            assert float(found[r, f]) == pytest.approx(expected, abs=1e-12)


def test_fnmr_at_own_thresholds_refuses_a_resample_that_needs_more_pairs_than_it_kept():
    # 200 people whose photos are all alike, then three whose pairs score lowest of all. Only those
    # three are drawn, so the threshold lies among the lowest scores.
    turns = torch.tensor([0, 120, 240]).deg2rad()
    apart = torch.stack([turns.cos(), turns.sin(), torch.zeros(3)], 1)
    emb = torch.cat([torch.tensor([[0.0, 0.0, 1.0]]).expand(200, 3), apart])
    weights = torch.tensor([[0.0] * 200 + [1.0] * 3])
    with pytest.raises(RuntimeError, match="pairs kept"):
        bfw_same_far.fnmr_at_own_thresholds(emb, torch.arange(203), cosine, weights, [0.1])


def compared(asian_men):
    """compare_groups' rows for Asian men by photo set, from three made-up runs. White men's FNMR is
    0.3, and asian_men {photo set: FNMR} gives Asian men's, 0.4 where it doesn't name one."""
    runs = [
        {"model": "iresnet18", "head": "arcface", "seed": s, "folder": f"{s}"} for s in range(3)
    ]
    rates = {}
    for photos in (*bfw.SETS, *SUBSETS):
        for fix in FIXES:
            for name in bfw.GROUPS.values():
                asian = name == "Asian men"
                rate = asian_men.get(photos, 0.4) if asian else 0.3
                strict = test_bfw.rates_around([rate], 0.01, asian)[0]
                rates[photos, fix, name] = np.stack([strict / 2, strict], 1)
    b = {"same_fars": [0.1, 0.01], "reference": "white_males"}
    rows = bfw_same_far.compare_groups(runs, [rates] * 3, OmegaConf.create({"eval": {"bfw": b}}))
    assert len(rows) == len(FIXES) * 2 * len(bfw.GROUPS) * (len(bfw.SETS) + len(SUBSETS))
    assert all(row["counts"] is None for row in rows if row["group"] in ("White men", "Black men"))
    ours = [row for row in rows if row["group"] == "Asian men" and row["fix"] == FIXES[0]]
    for loose, strict in zip(ours[: len(ours) // 2], ours[len(ours) // 2 :], strict=True):
        assert (loose["FAR"], strict["FAR"]) == (0.1, 0.01)
        assert loose["mean"] == pytest.approx(strict["mean"] / 2)
    return {row["photos"]: row for row in ours if row["FAR"] == 0.01}


def test_a_difference_counts_if_it_holds_with_and_without_doubtful_photos():
    rows = compared({})
    assert {row["counts"] for row in rows.values()} == {"higher"}
    assert rows[CLEAR]["against reference"]["value"] == pytest.approx(0.1, rel=0.01)
    for changed in ({CLEAR: 0.3}, {ALL: 0.3}, {ALL: 0.2}):
        rows = compared(changed)
        assert rows[CLEAR]["counts"] is None and rows[ALL]["counts"] is None
        assert {rows[photos]["counts"] for photos in SUBSETS} == {"higher"}
    # The other photo sets are judged one by one, and don't bear on the rule.
    rows = compared({"sharper half": 0.3, "identified": 0.2})
    assert rows[CLEAR]["counts"] == rows[ALL]["counts"] == "higher"
    assert [rows[photos]["counts"] for photos in SUBSETS] == [None, "higher", "lower"]


@pytest.fixture
def scored(small_bfw, tmp_path):
    """small_bfw's config after bfw.py has run, with the settings bfw_same_far.py adds."""
    public = tmp_path / "public.json"
    public.write_text(json.dumps({"as is: threshold at FAR 0.02": 0.6}))
    small_bfw.eval.bfw.update({"same_fars": [0.1, 0.02], "public_results": str(public)})
    bfw.run(small_bfw)
    return small_bfw


def test_run_end_to_end(scored, monkeypatch):
    drawn, resamples = [], bfw_same_far.resamples
    monkeypatch.setattr(
        bfw_same_far, "resamples", lambda *args: drawn.append(args) or resamples(*args)
    )
    summary = bfw_same_far.run(scored)
    n, n_sets = scored.eval.n_resamples, len(bfw.SETS) + len(SUBSETS)
    # Each group's draws are the ones bfw.py makes: seeded by its place in GROUPS.
    assert [(size, seed) for _, size, seed in drawn] == [(n, k) for k in range(8)] * (2 * n_sets)

    read = bfw.BFW(Path(scored.eval.bfw.archive))
    saved = torch.load(Path(scored.out_dir) / bfw.SAVED, weights_only=True)
    known = read.people != "asian_males/n1"  # who is in CASIA
    clear = known.copy()
    clear[np.flatnonzero(read.people == "asian_males/n0")[3]] = False  # the misfiled photo
    blurred = bfw_same_far.blurriness(torch.stack([face for face, _ in read])).numpy()
    alike = (saved["public"] @ saved["public"].T >= 0.6).numpy()
    found = np.array(
        [
            clear[k] and alike[k, others].mean() >= 0.5
            for k, name in enumerate(read.people)
            for others in [clear & (read.people == name) & (np.arange(len(read)) != k)]
        ]
    )
    sets = {
        CLEAR: clear,
        ALL: known,
        "sharper half": clear & (blurred <= np.median(blurred[clear])),
        "not enlarged": clear,  # made_up_photo's faces span at least 140 pixels
        "identified": found,
    }
    assert 0 < found.sum() < clear.sum()
    for photos, kept in sets.items():
        for folder, name in bfw.GROUPS.items():
            assert summary["photos"][photos][name] == (kept & (read.groups == folder)).sum()

    rows = {
        (row["photos"], row["fix"], row["FAR"]): row
        for row in summary["rows"]
        if row["group"] == "Asian men"
    }
    for seed, folder in enumerate(map(Path, scored.compare.runs)):
        run = torch.load(folder / "eval-val" / "embeddings_val.pt", weights_only=True)
        for photos in (CLEAR, ALL):
            kept = sets[photos] & (read.groups == "asian_males")
            emb = saved["embeddings"][seed][torch.as_tensor(kept)]
            person = np.unique(read.people[kept], return_inverse=True)[1]
            for fix in FIXES:
                scores = bfw.scorer(fix, emb, run, {}, k=5)(torch.arange(len(emb)), emb @ emb.T)
                for far in (0.1, 0.02):
                    expected = fnmr_by_hand(scores.numpy(), person, np.ones(len(emb)), far)
                    assert rows[photos, fix, far]["per run"][seed] == pytest.approx(expected)

    out = Path(scored.out_dir)
    text = (out / "same_far.md").read_text()
    for far in (0.1, 0.02):
        cells = " | ".join(bfw.show(rows[CLEAR, fix, far]) for fix in FIXES)
        section = text.split(f"## FAR {far:g}\n")[1].split("\n## ")[0]
        assert f"| IResNet-18 ArcFace | Asian men | {cells} |" in section
    for photos in sets:
        higher = [
            sum(rows[photos, fix, far]["counts"] == "higher" for fix in FIXES)
            for far in (0.02, 0.1)
        ]
        number = summary["photos"][photos]["Asian men"]
        assert f"| {photos} | Asian men | {number} | {higher[0]} | {higher[1]} |" in text
    # Compared as text, as an interval is nan where a resample has no same-person pairs.
    assert json.loads((out / "same_far.json").read_text(), parse_constant=str) == json.loads(
        json.dumps(summary), parse_constant=str
    )


def test_run_refuses_embeddings_of_other_photos(scored):
    path = Path(scored.out_dir) / bfw.SAVED
    saved = torch.load(path, weights_only=True)
    torch.save({**saved, "people": saved["people"][::-1]}, path)
    with pytest.raises(SystemExit, match="other photos"):
        bfw_same_far.run(scored)
