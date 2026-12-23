"""bfw.py: reading BFW's archive, aligning its photos, finding what to leave out, counting errors by
group, and the rule for a difference between groups. The photos are made up, in an archive laid out
as BFW's is."""

import hashlib
import io
import json
import os
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import TensorDataset

from face_verif_gen import bfw, evaluate, metrics
from face_verif_gen.evaluate import FIXES
from face_verif_gen.fixes import COHORT_RANGE, unsure_direction
from face_verif_gen.pipeline import TEMPLATE
from face_verif_gen.verify import bin_edges, cosine, embed, pair_histograms, pick_faces


def found_face(points, confidence=0.99):
    """A face as BFW's table of detections holds it, from its landmarks in TEMPLATE's order. BFW's
    left_eye is the one on the photo's left. The table's order here is another one."""
    left_eye, right_eye, nose, mouth_left, mouth_right = map(tuple, np.asarray(points).tolist())
    keypoints = {"nose": nose, "mouth_right": mouth_right, "mouth_left": mouth_left}
    keypoints |= {"right_eye": right_eye, "left_eye": left_eye}
    return {"box": [1, 2, 3, 4], "confidence": np.float64(confidence), "keypoints": keypoints}


def write_archive(path, photos):
    """An archive laid out as BFW's, from {photo's name: (its pixels, the faces found in it)}."""
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as files:
        for name, (pixels, _) in photos.items():
            jpeg = io.BytesIO()
            Image.fromarray(pixels).save(jpeg, "JPEG", quality=95)
            files.writestr(f"Users/someone/bfw/uncropped-face-samples/{name}", jpeg.getvalue())
    with zipfile.ZipFile(path, "w") as files:
        files.writestr(bfw.PHOTOS, inner.getvalue())
        faces = {name: found for name, (_, found) in photos.items()}
        files.writestr(bfw.FACES, pickle.dumps(faces))
    return path


def test_bfw_reads_each_photos_group_person_and_surest_face(tmp_path):
    grey = np.full((40, 40, 3), 60, dtype=np.uint8)
    points = TEMPLATE.round()
    photos = {
        "white_males/n2/0001_01.jpg": (grey, [found_face(points)]),
        "asian_females/n1/0003_01.jpg": (grey, []),
        "asian_females/n1/0002_01.jpg": (
            grey,
            [found_face(points + 1, 0.8), found_face(points + 2, 0.9), found_face(points + 3, 0.7)],
        ),
    }
    read = bfw.BFW(write_archive(tmp_path / "bfw.zip", photos))
    assert len(read) == 2  # no face was found in 0003_01.jpg
    assert read.groups.tolist() == ["asian_females", "white_males"]
    assert read.people.tolist() == ["asian_females/n1", "white_males/n2"]
    np.testing.assert_array_equal(read.points, [points + 2, points])


def test_bfw_puts_each_photos_landmarks_on_the_template(tmp_path):
    photos, corner = {}, np.array([20, 100])  # in the aligned photo, at the lower left
    for k in range(3):
        size, moved = 1.5 + 0.2 * k, [20 + 3 * k, 30 - 2 * k]
        points = np.round(TEMPLATE * size + moved)
        pixels = np.full((260, 260, 3), 60, dtype=np.uint8)
        for x, y in points.astype(int):
            pixels[y - 2 : y + 3, x - 2 : x + 3] = 255
        x, y = (corner * size + moved).astype(int)
        pixels[y - 8 : y + 9, x - 8 : x + 9] = [255, 0, 0]
        photos[f"black_males/n{k}/0001_01.jpg"] = (pixels, [found_face(points)])
    read = bfw.BFW(write_archive(tmp_path / "bfw.zip", photos))
    for face, blank in read:
        assert face.shape == (3, 112, 112) and face.dtype == torch.uint8 and blank == 0
        for x, y in TEMPLATE.round().astype(int):
            assert face[:, y, x].min() > 180  # a dot, on grey 60
        assert face.float().mean() < 80
        red, green, blue = face[:, corner[1], corner[0]].tolist()
        assert red > 200 and max(green, blue) < 60  # neither mirrored nor with channels swapped


def test_bfw_refuses_a_pickle_naming_anything_but_numbers(tmp_path):
    class Harmful:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "made"),)

    with zipfile.ZipFile(tmp_path / "bfw.zip", "w") as files:
        files.writestr(bfw.FACES, pickle.dumps(Harmful()))
    with pytest.raises(pickle.UnpicklingError, match="mkdir is not allowed"):
        bfw.BFW(tmp_path / "bfw.zip")
    assert not (tmp_path / "made").exists()


def test_download_fetches_the_archive_once_and_refuses_another(tmp_path):
    source, archive = tmp_path / "source.zip", tmp_path / "data" / "bfw.zip"
    source.write_bytes(b"BFW")
    expected = hashlib.sha256(b"BFW").hexdigest()
    b = {"url": source.as_uri(), "archive": str(archive), "sha256": expected}
    cfg = OmegaConf.create({"eval": {"bfw": b}})
    assert bfw.download(cfg) == archive and archive.read_bytes() == b"BFW"
    source.unlink()
    assert bfw.download(cfg) == archive  # not fetched again
    archive.write_bytes(b"something else")
    with pytest.raises(SystemExit, match="isn't the file expected"):
        bfw.download(cfg)


class Corner(torch.nn.Module):
    """A stand-in model whose embedding is the photo's first four pixels, in red."""

    def forward(self, x):
        return x[:, 0, 0, :4]


def corners(rows):
    """Photos that Corner gives these embeddings, before scaling to unit length."""
    photos = torch.full((len(rows), 3, 4, 4), 128, dtype=torch.uint8)
    photos[:, 0, 0] = ((torch.tensor(rows) + 1) * 127.5).round().to(torch.uint8)
    return photos


class Labelled(TensorDataset):
    """A split of CASIA's stand-in: photos, and whose each is."""

    def __init__(self, photos, labels):
        super().__init__(photos, torch.zeros(len(photos)))
        self.labels = np.array(labels)


def test_check_photos_finds_people_in_casia_and_misfiled_photos(monkeypatch):
    a, b, c, d = np.eye(4).tolist()
    near_a, near_b = [0.9, 0.3, 0, 0], [0.2, 0.9, 0.2, 0]
    a_in_casia = [near_a, [0.9, 0, 0.4, 0], [0.7, 0, 0, 0.7]]  # one more than are averaged
    casia = {
        "train": Labelled(corners([*a_in_casia, d]), [0, 0, 0, 1]),
        "val": Labelled(corners([[-1, -1, -1, 0]]), [0]),
        "test": Labelled(corners([[-1, 0, 0, 0], near_b, b]), [0, 1, 1]),
    }
    monkeypatch.setattr(bfw, "dataset", lambda cfg, split: casia[split])
    monkeypatch.setattr(bfw, "OnnxModel", lambda path: Corner())
    monkeypatch.setattr(bfw.public_model, "prepare", lambda pc: None)
    ev = {"batch_size": 2, "num_workers": 0, "face_seed": 0, "per_identity": 2}
    cfg = OmegaConf.create({"eval": ev, "pipeline": {}})
    # B's last photo is one of C's. C's last photo is unlike its others, but is still nearest to C.
    people = ["g/C", "g/A", "g/A", "g/B", "g/B", "g/B", "g/C", "g/C", "g/C"]
    rows = [c, a, near_a, b, b, c, c, c, [0.1, 0.1, 0.5, 0.8]]
    photos = TensorDataset(corners(rows), torch.zeros(9))
    checked = bfw.check_photos(photos, np.array(people), cfg)
    assert checked["doubtful"].tolist() == [False] * 5 + [True] + [False] * 3
    expected = F.normalize(torch.tensor(rows), dim=1)
    torch.testing.assert_close(checked["public"], expected, atol=0.01, rtol=0)

    def mean(rows):
        return F.normalize(torch.tensor(rows), dim=1).mean(0)

    averaged = [a_in_casia[i] for i in pick_faces(np.zeros(3), 2, seed=0)]
    expected = float(F.cosine_similarity(mean([a, near_a]), mean(averaged), dim=0))
    nearest = checked["nearest"]
    assert nearest["g/A"] == [pytest.approx(expected, abs=0.005), "train", 0]
    assert nearest["g/B"][0] > 0.85 and nearest["g/B"][1:] == ["test", 1]
    assert nearest["g/C"][0] < 0.6


def test_photo_sets_leave_out_people_in_casia_and_then_doubtful_photos():
    checked = {
        "nearest": {"g/A": [0.6, "val", 1], "g/B": [0.59, "train", 2]},
        "doubtful": torch.tensor([False, True, False, True]),
    }
    assert bfw.in_casia(checked, 0.6) == {"g/A": 0.6}
    sets = bfw.photo_sets(np.array(["g/A", "g/A", "g/B", "g/B"]), checked, 0.6)
    assert {name: keep.tolist() for name, keep in sets.items()} == {
        CLEAR: [False, False, True, False],
        ALL: [False, False, True, True],
    }


def test_split_groups_numbers_each_groups_people(tmp_path):
    grey, face = np.full((9, 9, 3), 60, dtype=np.uint8), found_face(TEMPLATE)
    names = [f"{folder}/n{k}/{n}.jpg" for folder in bfw.GROUPS for k in (7, 3) for n in range(3)]
    read = bfw.BFW(write_archive(tmp_path / "bfw.zip", {name: (grey, [face]) for name in names}))
    keep = np.ones(len(read), dtype=bool)
    first = np.flatnonzero(read.people == "black_females/n3")[0]
    keep[first] = False
    groups = bfw.split_groups(read, keep)
    assert [group.name for group in groups] == list(bfw.GROUPS.values())
    group = groups[3]
    assert group.name == "Black women" and first not in group.photos
    assert set(read.groups[group.photos]) == {"black_females"}
    assert read.people[group.photos].tolist() == ["black_females/n3"] * 2 + ["black_females/n7"] * 3
    assert group.person.tolist() == [0, 0, 1, 1, 1]
    pairs = {"same-person pairs": 1 + 3, "different-person pairs": 2 * 3}
    assert group.counts() == {"people": 2, "photos": 5, **pairs}


def made_up_run(seed=0, n_people=9, n_photos=4, dim=8):
    """Embeddings and whose each is, with a run's saved evaluation: its cohort, ruined photos and
    unsure cutoff."""
    torch.manual_seed(seed)
    centres = torch.randn(n_people, dim)
    person = torch.arange(n_people).repeat_interleave(n_photos)[1:]  # one has a photo fewer
    emb = F.normalize(centres[person] + 0.8 * torch.randn(len(person), dim), dim=1)
    cohort, ruined = (F.normalize(torch.randn(k, dim), dim=1) for k in (50, 20))
    return emb, person, {"cohort": cohort, "train ruined": ruined}, {"unsure cutoff": 0.5}


@pytest.mark.parametrize("fix", FIXES)
def test_error_rates_match_pair_histograms_for_resampled_people(fix):
    # verify.pair_histograms, which evaluate.py's results come from, weights people the same way.
    emb, person, saved, results = made_up_run()
    score = bfw.scorer(fix, emb, saved, results, k=10)
    lo, hi = COHORT_RANGE if fix == "cohort normalisation" else (-1.0, 1.0)
    edges = bin_edges(lo, hi)
    thresholds = [float(edges[np.searchsorted(edges, x)]) for x in (0.05, 0.3, 0.6)]
    errors = bfw.count_errors(emb, person, score, thresholds, chunk=7)
    weights = torch.cat([torch.ones(1, 9), bfw.resamples(9, 5, seed=1)])
    far, fnmr = errors.rates(weights)
    assert far.shape == fnmr.shape == (6, 3)
    assert 0 < far[0, 0] < 1 and 0 < fnmr[0, 2] < 1
    for r, w in enumerate(weights):
        genuine, impostor = pair_histograms(emb, person, score, w, lo, hi)
        for t, threshold in enumerate(thresholds):
            tar, expected = metrics.rates_at_threshold(edges, edges, threshold, genuine, impostor)
            assert float(far[r, t]) == pytest.approx(expected, abs=1e-12)
            assert float(fnmr[r, t]) == pytest.approx(1 - tar, abs=1e-12)


def test_rates_match_evaluate_for_every_fix():
    torch.manual_seed(0)
    settings = {key: 0 for key in evaluate.EMBEDDING_SETTINGS} | {"split": "val"}
    person = torch.arange(30).repeat_interleave(5)
    emb = F.normalize(torch.randn(30, 16)[person] + 0.9 * torch.randn(150, 16), dim=1)
    cohort, ruined = (F.normalize(torch.randn(n, 16), dim=1) for n in (80, 40))
    val = {"emb": emb, "labels": person, "paths": [f"p{k}" for k in range(150)], "ruined": emb}
    saved = {"settings": settings, "cohort": cohort, "train ruined": ruined, "val": val}
    ev = {"far_targets": [0.01, 0.001], "cohort_k": 10, "unsure_share": 0.1, "n_resamples": 2}
    ev |= {"culprit_pairs": 5, "culprit_reference": None}
    cfg = OmegaConf.create({"eval": {**settings, **ev}})
    results = evaluate.score(saved, cfg, torch.device("cpu"))
    rates = set()
    for fix in FIXES:
        thresholds = [results[f"{fix}: threshold at FAR {far:g}"] for far in ev["far_targets"]]
        score = bfw.scorer(fix, emb, saved, results, ev["cohort_k"])
        far, fnmr = bfw.count_errors(emb, person, score, thresholds).rates(torch.ones(1, 30))
        for t, target in enumerate(ev["far_targets"]):
            accepted = results[f"{fix}: FAR at FAR {target:g}, val threshold"]
            assert float(far[0, t]) == pytest.approx(accepted, abs=1e-12)
            tar = results[f"{fix}: TAR at FAR {target:g}, val threshold"]
            assert 1 - float(fnmr[0, t]) == pytest.approx(tar, abs=1e-12)
        rates.add(float(fnmr[0, 0]))
    assert len(rates) == len(FIXES)  # each fix changes the rates, so none stands in for another


def test_a_score_at_the_threshold_is_accepted():
    # Person 0's two photos match exactly; person 1's differ, and one matches person 0's.
    emb, person = torch.eye(2)[[0, 0, 1, 0]], torch.tensor([0, 0, 1, 1])
    far, fnmr = bfw.count_errors(emb, person, cosine, [1.0]).rates(torch.ones(1, 2))
    assert (float(far), float(fnmr)) == (0.5, 0.5)


def test_resamples_draw_as_many_people_as_there_are():
    drawn = bfw.resamples(30, 200, seed=0)
    assert drawn.shape == (200, 30) and (drawn.sum(1) == 30).all()
    assert (drawn == 0).any() and drawn.max() > 1
    assert torch.equal(drawn, bfw.resamples(30, 200, seed=0))
    assert not torch.equal(drawn, bfw.resamples(30, 200, seed=1))


def rates_around(per_run, spread, seed):
    """(runs, 1 + 400): each run's rate, then resampled rates spread around it."""
    noise = np.random.default_rng(seed).normal(0, spread, (1, 400))  # shared by the runs
    per_run = np.array(per_run)[:, None]
    return np.hstack([per_run, per_run + noise])


@pytest.mark.parametrize(
    ("group", "spread", "holds"),
    [
        ([0.040, 0.042, 0.038], 0.002, "higher"),  # 4 times the reference's 0.01
        ([0.005, 0.006, 0.004], 0.0004, "lower"),
        ([0.011, 0.012, 0.013], 0.002, None),  # intervals that include no difference
        ([0.009, 0.008, 0.009], 0.002, None),
        ([0.020, 0.009, 0.022], 0.001, None),  # a clear mean, but one run the other way
        ([0.004, 0.011, 0.005], 0.0004, None),
    ],
)
def test_a_difference_holds_only_if_the_interval_and_every_run_agree(group, spread, holds):
    reference = rates_around([0.010, 0.0100001, 0.0099999], 0.0004, seed=1)
    for measure, none in (("FAR", 1.0), ("FNMR", 0.0)):
        found = bfw.against(rates_around(group, spread, seed=0), reference, measure)
        assert found["holds"] == holds
        value = np.mean(group) / 0.01 if measure == "FAR" else np.mean(group) - 0.01
        assert found["value"] == pytest.approx(value, rel=1e-3)
        low, high = found["95% interval"]
        assert low < found["value"] < high
        runs_disagree = min(group) < 0.01 < max(group)
        assert (low <= none <= high) == (holds is None and not runs_disagree)


def test_the_interval_is_the_middle_95_percent():
    group = np.r_[0.4, np.linspace(0, 1, 1001)][None]
    found = bfw.against(group, np.zeros_like(group), "FNMR")
    assert found["value"] == 0.4 and found["95% interval"] == pytest.approx([0.025, 0.975])


def test_an_undefined_ratio_never_holds():
    # In some resamples neither group has a false accept, so their ratio, 0 / 0, is nan.
    some, none = np.array([[0.004, 0.004, 0.004, 0.0]]), np.array([[0.001, 0.001, 0.001, 0.0]])
    found = bfw.against(np.tile(some, (3, 1)), np.tile(none, (3, 1)), "FAR")
    assert np.isnan(found["95% interval"]).all() and found["holds"] is None


def compared(far=(0.005, 0.005), fnmr=(0.4, 0.4), accepts=((500, 500), (900, 900))):
    """compare_groups' rows for Asian men, by measure and photo set, from three made-up runs. White
    men have a FAR of 0.001 and an FNMR of 0.3. The arguments are Asian men's FAR and FNMR in each
    photo set, and each group's false accepts in each photo set, White men's first."""
    runs = [
        {"model": "iresnet18", "head": "arcface", "seed": s, "folder": f"{s}"} for s in range(3)
    ]
    rates = {}
    for fix in FIXES:
        for name in bfw.GROUPS.values():
            asian = name == "Asian men"
            for k, photos in enumerate(bfw.SETS):
                rates[photos, fix, 0.001, name] = {
                    "FAR": rates_around([far[k] if asian else 0.001], 0.0001, asian)[0],
                    "FNMR": rates_around([fnmr[k] if asian else 0.3], 0.01, asian)[0],
                    "false accepts": accepts[asian][k],
                }
    b = {"far_targets": [0.001], "reference": "white_males"}
    rows = bfw.compare_groups(runs, [rates] * 3, OmegaConf.create({"eval": {"bfw": b}}))
    assert len(rows) == len(FIXES) * 2 * len(bfw.GROUPS) * len(bfw.SETS)
    assert all(row["against reference"] is None for row in rows if row["group"] == "White men")
    return {(row["measure"], row["photos"]): row for row in rows if row["group"] == "Asian men"}


CLEAR, ALL = bfw.SETS


def test_a_difference_counts_only_if_it_holds_in_both_photo_sets():
    both = compared()
    for photos in bfw.SETS:
        assert both["FAR", photos]["counts"] == both["FNMR", photos]["counts"] == "higher"
        assert both["FAR", photos]["against reference"]["value"] == pytest.approx(5, rel=0.01)
        assert both["FNMR", photos]["against reference"]["value"] == pytest.approx(0.1, rel=0.01)
    assert compared(fnmr=(0.2, 0.2))["FNMR", CLEAR]["counts"] == "lower"
    for fnmr in ((0.4, 0.3), (0.3, 0.4), (0.4, 0.2)):  # in one set only, or in opposite directions
        rows = compared(fnmr=fnmr)
        assert rows["FNMR", CLEAR]["counts"] is None and rows["FNMR", ALL]["counts"] is None
        assert rows["FAR", CLEAR]["counts"] == "higher"
    assert rows["FNMR", CLEAR]["against reference"]["holds"] == "higher"
    assert rows["FNMR", ALL]["against reference"]["holds"] == "lower"


@pytest.mark.parametrize("few", [((29, 500), (900, 900)), ((500, 500), (29, 900))])
def test_a_far_resting_on_few_errors_is_not_compared(few):
    rows = compared(accepts=few)  # too few without the doubtful photos, enough with them
    assert rows["FAR", CLEAR]["against reference"] is None
    assert rows["FAR", ALL]["against reference"]["holds"] == "higher"
    assert rows["FAR", CLEAR]["counts"] is None and rows["FAR", ALL]["counts"] is None
    assert rows["FNMR", CLEAR]["counts"] == "higher"  # false accepts don't bear on FNMR
    assert compared(accepts=((30, 30), (30, 30)))["FAR", CLEAR]["counts"] == "higher"


def test_show():
    rows = compared()
    assert bfw.show(rows["FNMR", CLEAR]).startswith("40.0%, ▲ +10.0 [")
    assert bfw.show(rows["FAR", CLEAR]).startswith("5.0e-03, ▲ 5.00× [4.")
    assert bfw.show(compared(fnmr=(0.2, 0.2))["FNMR", CLEAR]).startswith("20.0%, ▼ -10.0 [")
    # A mark is for a difference that counts, not for one that holds in this photo set only.
    assert bfw.show(compared(fnmr=(0.4, 0.3))["FNMR", CLEAR]).startswith("40.0%, +10.0 [")
    versus = {"value": -0.0002, "95% interval": [-0.01, 0.12]}
    row = {"measure": "FNMR", "mean": 0.25, "against reference": versus, "counts": None}
    assert bfw.show(row) == "25.0%, +0.0 [-1.0, +12.0]"
    assert bfw.show({**row, "measure": "FAR", "against reference": None}) == "2.5e-01"


class Flat(torch.nn.Module):
    """A stand-in model: random projections of the photo shrunk to 4 x 4, that ignore flat grey."""

    def __init__(self, seed, dim):
        super().__init__()
        weight = torch.randn(3 * 16, dim, generator=torch.Generator().manual_seed(seed))
        self.weight = weight - weight.mean(0)

    def forward(self, x):
        return F.adaptive_avg_pool2d(x, 4).flatten(1) @ self.weight.to(x.device)


PEOPLE, PHOTOS = 6, 4  # in each group of the archive below


def made_up_photo(person, n):
    """A photo of a person, whose face is a 4 x 4 pattern of colours, a little different in each
    photo; and the face's landmarks. Faces differ in size and place."""
    pattern = np.random.default_rng(person).uniform(60, 195, (4, 4, 3))
    pattern += np.random.default_rng([person, n]).normal(0, 30, (4, 4, 3))
    size, left, top = 140 + 20 * n, 10 + n, 20 - n
    face = Image.fromarray(pattern.clip(0, 255).astype(np.uint8)).resize((size, size), 0)
    canvas = Image.new("RGB", (240, 240), (128, 128, 128))
    canvas.paste(face, (left, top))
    return np.asarray(canvas), found_face(TEMPLATE * size / 112 + [left, top])


@pytest.fixture
def small_bfw(tmp_path, monkeypatch):
    """A config for run(): an archive with PEOPLE people in each group, stand-ins for the public
    model and CASIA, and two runs, with their own weights and thresholds.

    The second Asian man is in CASIA's val people. A photo of the third Asian man is filed under
    the first.
    """
    photos = {}
    for g, folder in enumerate(bfw.GROUPS):
        for k in range(PEOPLE):
            for n in range(PHOTOS):
                person = 10 * g + k
                if (folder, k, n) == ("asian_males", 0, 3):
                    person += 2
                pixels, face = made_up_photo(person, n + 10 * (person % 10 != k))
                photos[f"{folder}/n{k}/{n}.jpg"] = (pixels, [face])
    archive = write_archive(tmp_path / "bfw.zip", photos)
    shared = bfw.BFW(archive)
    casia = torch.stack([face for face, _ in shared])[shared.people == "asian_males/n1"]
    noise = torch.randint(0, 255, casia.shape, generator=torch.manual_seed(0)).to(torch.uint8)
    splits = {"train": noise, "val": casia, "test": noise.flip(0)}
    labels = [0] * len(casia)
    monkeypatch.setattr(bfw, "dataset", lambda cfg, split: Labelled(splits[split], labels))
    monkeypatch.setattr(bfw, "OnnxModel", lambda path: Flat(9, dim=64))
    monkeypatch.setattr(bfw.public_model, "prepare", lambda pc: None)
    # Each run's weights file names its folder, run0 or run1.
    monkeypatch.setattr(
        bfw, "load_model", lambda cfg: Flat(int(Path(cfg.eval.weights).parent.name[3:]), dim=3)
    )

    settings, runs = {key: 0 for key in evaluate.EMBEDDING_SETTINGS} | {"per_identity": 20}, []
    torch.manual_seed(0)
    for seed in range(2):
        folder = tmp_path / f"run{seed}"
        (folder / "eval-val").mkdir(parents=True)
        torch.save({}, folder / "model.pt")
        saved = {
            "settings": settings,
            "run": {"model": "iresnet18", "head": "arcface", "seed": seed},
            "cohort": F.normalize(torch.randn(30, 3), dim=1),
            "train ruined": F.normalize(torch.randn(10, 3), dim=1),
        }
        torch.save(saved, folder / "eval-val" / "embeddings_val.pt")
        # These flag some of the photos, and wrongly accept and reject some pairs.
        thresholds = {
            f"{fix}: threshold at FAR {far:g}": lowest + 0.2 * t + 0.02 * seed
            for t, far in enumerate((0.001, 0.0001))
            for fix, lowest in zip(FIXES, (0.4, 0.5, -2.0), strict=True)
        }
        (folder / "eval-val" / "results_val.json").write_text(
            json.dumps({"unsure cutoff": 0.5 + 0.1 * seed, **thresholds})
        )
        runs.append(str(folder))
    b = {"archive": str(archive), "sha256": bfw.sha256(archive), "reference": "white_males"}
    b |= {"far_targets": [0.001, 0.0001], "same_person": 0.9}
    ev = {**settings, "batch_size": 16, "num_workers": 0, "cohort_k": 5, "n_resamples": 20}
    ev |= {"weights": None, "bfw": b}
    out = str(tmp_path / "out")
    cfg = {"eval": ev, "compare": {"runs": runs}, "pipeline": {}, "out_dir": out}
    return OmegaConf.create(cfg)


def test_run_end_to_end(small_bfw, monkeypatch):
    drawn, resamples = [], bfw.resamples
    monkeypatch.setattr(bfw, "resamples", lambda *args: drawn.append(args) or resamples(*args))
    summary = bfw.run(small_bfw)
    assert list(summary["people in CASIA"]) == ["asian_males/n1"]
    assert summary["highest cosine of the others"] < 0.9
    doubtful = {name: 0 for name in bfw.GROUPS.values()} | {"Asian men": 1}
    assert summary["doubtful photos"] == doubtful
    n, per_person = PEOPLE * PHOTOS, PHOTOS * (PHOTOS - 1) // 2
    assert summary["groups"]["White men"] == {
        "people": PEOPLE,
        "photos": n,
        "same-person pairs": PEOPLE * per_person,
        "different-person pairs": n * (n - 1) // 2 - PEOPLE * per_person,
    }
    assert summary["groups"]["Asian men"]["people"] == PEOPLE - 1
    assert summary["groups"]["Asian men"]["photos"] == n - PHOTOS - 1
    # Each group's people are drawn separately, and the same draws serve every run and photo set.
    assert len(set(drawn[:8])) == 8 and drawn == drawn[:8] * 4

    # The Asian men's rates, counted here from the matrix of every pair's score.
    read = bfw.BFW(Path(small_bfw.eval.bfw.archive))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = {
        (row["photos"], row["fix"], row["FAR target"], row["measure"]): row
        for row in summary["rows"]
        if row["group"] == "Asian men"
    }
    everyone = (read.groups == "asian_males") & (read.people != "asian_males/n1")
    clear = everyone.copy()
    clear[np.flatnonzero(read.people == "asian_males/n0")[3]] = False
    for seed, run in enumerate(summary["runs"]):
        embeddings = embed(Flat(seed, dim=3).eval(), read, range(len(read)), device).cpu()
        folder = Path(small_bfw.compare.runs[seed]) / "eval-val"
        val = json.loads((folder / "results_val.json").read_text())
        saved = torch.load(folder / "embeddings_val.pt", weights_only=True)
        for photos, kept in ((ALL, everyone), (CLEAR, clear)):
            emb, people = embeddings[torch.as_tensor(kept)], read.people[kept]
            pairs = np.triu(np.ones((len(emb), len(emb)), dtype=bool), 1)
            same = people[:, None] == people[None]
            for fix in FIXES:
                score = bfw.scorer(fix, emb, saved, val, k=5)
                scores = score(torch.arange(len(emb)), emb @ emb.T).numpy()
                for far in (0.001, 0.0001):
                    accepted = scores >= val[f"{fix}: threshold at FAR {far:g}"]
                    wrong = {
                        "FAR": accepted[pairs & ~same].mean(),
                        "FNMR": 1 - accepted[pairs & same].mean(),
                    }
                    for measure, rate in wrong.items():
                        assert 0 < rate < 1
                        found = rows[photos, fix, far, measure]["per run"][seed]
                        assert found == pytest.approx(rate)
        flagged = embeddings[torch.as_tensor(clear)] @ unsure_direction(saved["train ruined"])
        flagged = float((flagged >= val["unsure cutoff"]).float().mean())
        assert 0 < flagged < 1 and run["unsure"]["Asian men"] == pytest.approx(flagged)

    out = Path(small_bfw.out_dir)
    written = torch.load(out / bfw.SAVED, weights_only=True)
    assert written["people"] == read.people.tolist() and written["runs"] == summary["runs"]
    assert written["doubtful"].nonzero().tolist() == [[np.flatnonzero(everyone & ~clear)[0]]]
    assert written["nearest"]["asian_males/n1"][1:] == ["val", 0]
    for seed, emb in enumerate(written["embeddings"]):
        torch.testing.assert_close(
            emb, embed(Flat(seed, dim=3).eval(), read, range(len(read)), device).cpu()
        )
    text = (out / "bfw.md").read_text()
    assert "| Asian men | 5 | 19 |" in text and "| IResNet-18 ArcFace, seed 1 |" in text
    for far in (0.001, 0.0001):
        cells = {
            photos: " | ".join(bfw.show(rows[photos, fix, far, "FNMR"]) for fix in FIXES)
            for photos in bfw.SETS
        }
        assert f"| IResNet-18 ArcFace | Asian men | {cells[CLEAR]} |" in text
        assert cells[ALL] not in text
    assert json.loads((out / "bfw.json").read_text()) == summary


def test_an_edge_folder_is_scored_with_its_int8_model(small_bfw, monkeypatch):
    read, load = [], bfw.load_model
    monkeypatch.setattr(bfw, "load_model", lambda cfg: read.append(cfg.eval.weights) or load(cfg))
    run, edge = map(Path, small_bfw.compare.runs)
    (edge / "int8.onnx").touch()
    bfw.run(small_bfw)
    assert read == [str(run / "model.pt"), str(edge / "int8.onnx")]


def test_run_refuses_embeddings_made_with_other_settings(small_bfw):
    small_bfw.eval.face_seed = 1  # the thresholds were set on other photos than these pick
    with pytest.raises(SystemExit, match="other settings: face_seed"):
        bfw.run(small_bfw)
