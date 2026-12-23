"""training_groups.py: the classifier, how a person's photos are combined, how the shares allow for
the classifier's mistakes, and the whole estimate on made-up people whose groups are known."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from torch.utils.data import TensorDataset

from face_verif_gen import bfw, training_groups
from face_verif_gen.model import imagenet_scale
from face_verif_gen.training_groups import (
    Classifier,
    Features,
    by_person,
    fit_power,
    held_out,
    right,
    shares,
    train,
)


def test_features_are_the_class_token_and_the_mean_patch():
    model = Features(pretrained=False).eval()
    photos = torch.rand(2, 3, 112, 112) * 2 - 1
    with torch.no_grad():
        # A class token, four registers and 8 x 8 patches.
        assert model.backbone.forward_features(imagenet_scale(photos)).shape == (2, 5 + 64, 768)
        assert model(photos).shape == (2, 2 * 768)
    seen = []
    tokens = torch.cat([torch.tensor([7.0]), torch.full((4,), 1000.0), torch.arange(64.0)])

    def forward_features(x):
        seen.append(x)
        return tokens[None, :, None].expand(len(x), -1, 3)

    del model.backbone
    model.backbone = SimpleNamespace(num_prefix_tokens=5, forward_features=forward_features)
    assert model(photos).tolist() == [[7, 7, 7, 31.5, 31.5, 31.5]] * 2
    assert torch.equal(seen[0], imagenet_scale(photos))


def made_up_people(n_people, n_photos, spread, dim=6, seed=0):
    """Features of n_people people's photos, whose each is, and each person's group. Every group
    has a centre, every person lies near their group's, and every photo near its person."""
    torch.manual_seed(seed)
    centres = 3 * torch.randn(len(bfw.GROUPS), dim)
    group = torch.arange(n_people) % len(bfw.GROUPS)
    people = centres[group] + spread * torch.randn(n_people, dim)
    person = torch.arange(n_people).repeat_interleave(n_photos)
    return people[person] + 0.5 * torch.randn(len(person), dim), person, group


def test_the_classifier_is_penalised_logistic_regression():
    x, person, group = made_up_people(40, 6, spread=2)
    x = x * torch.tensor([1, 100, 0.01, 1, 1, 1]) + 5  # the features' scales don't matter
    weights = torch.rand(len(x))
    w = weights / weights.sum()
    mean = w @ x
    standard = (x - mean) / (w @ (x - mean) ** 2).sqrt()
    expected = LogisticRegression(C=1 / 0.05, tol=1e-8, max_iter=5000)
    expected.fit(standard.numpy(), group[person].numpy(), sample_weight=w.numpy())
    found = Classifier(x, group[person], weights, l2=0.05)(x)
    np.testing.assert_allclose(
        found.exp().numpy(), expected.predict_proba(standard.numpy()), atol=1e-3
    )


def test_people_and_groups_count_the_same_however_many_photos_and_people_they_have():
    x, person, group = made_up_people(24, 4, spread=2)
    everyone = torch.ones(24)
    expected = train(x, person, group, everyone, 0.03)(x)

    def same(other):
        return torch.allclose(other(x).exp(), expected.exp(), atol=1e-3)

    ours = person == 5
    more_photos = torch.cat([x, x[ours], x[ours]]), torch.cat([person, person[ours], person[ours]])
    assert same(train(*more_photos, group, everyone, 0.03))
    whole_group = group[person] == 3  # copied, as people of their own
    more_people = (
        torch.cat([x, x[whole_group]]),
        torch.unique(torch.cat([person, person[whole_group] + 24]), return_inverse=True)[1],
        torch.cat([group, group[group == 3]]),
    )
    assert same(train(*more_people, torch.ones(27), 0.03))
    # Being drawn twice is having a copy, and being drawn 0 times is being left out.
    drawn = everyone.clone()
    drawn[5], drawn[13] = 2, 0  # both in group 5
    kept = person != 13
    copied = (
        torch.cat([x[kept], x[ours]]),
        torch.cat([person[kept] - (person[kept] > 13).long(), torch.full((4,), 23)]),
        torch.cat([group[torch.arange(24) != 13], group[5:6]]),
    )
    again, copy = train(x, person, group, drawn, 0.03), train(*copied, everyone, 0.03)
    assert torch.allclose(again(x).exp(), copy(x).exp(), atol=1e-3)
    assert not same(again)


def test_a_persons_log_probabilities_are_the_mean_of_their_photos():
    p = torch.tensor([[0.5, 0.5], [0.1, 0.9], [0.2, 0.8], [0.9, 0.1]])
    found = by_person(p.log(), torch.tensor([1, 0, 0, 1])).exp()
    expected = [[(0.1 * 0.2) ** 0.5, (0.9 * 0.8) ** 0.5], [(0.5 * 0.9) ** 0.5, (0.5 * 0.1) ** 0.5]]
    np.testing.assert_allclose(found.numpy(), expected, rtol=1e-6)


def even_probabilities(group, noise, seed=0):
    """Each person's log probability of each group, up to a constant, from a measurement of them
    with normal noise, if every group were as likely."""
    where = torch.eye(len(bfw.GROUPS), dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    seen = where[group] + noise * torch.randn(len(group), 8, generator=generator).double()
    return -((seen[:, None] - where) ** 2).sum(2) / (2 * noise**2)


def test_fit_power_undoes_probabilities_that_are_too_sure():
    group = torch.arange(8000) % 8
    log_p = even_probabilities(group, noise=0.5)
    assert fit_power(log_p, group) == pytest.approx(1, abs=0.05)
    assert fit_power(3 * log_p, group) == pytest.approx(1 / 3, abs=0.02)
    assert fit_power(log_p / 3, group) == pytest.approx(3, abs=0.15)


TRUE = torch.tensor([0.48, 0.33, 0.06, 0.04, 0.03, 0.03, 0.02, 0.01], dtype=torch.float64)


def test_shares_allow_for_the_people_a_classifier_gets_wrong():
    group = torch.repeat_interleave(torch.arange(8), (TRUE * 40_000).long())
    p = even_probabilities(group, noise=0.5).softmax(1)
    found, given = shares(p)
    assert (found - TRUE).abs().max() < 0.01
    counted = torch.bincount(p.argmax(1), minlength=8) / len(p)
    assert (counted - TRUE).abs().max() > 0.04  # as the classifier's guesses alone would be
    expected = p * found
    torch.testing.assert_close(given, expected / expected.sum(1, keepdim=True), atol=1e-6, rtol=0)
    torch.testing.assert_close(given.mean(0), found, atol=1e-6, rtol=0)


def test_shares_of_people_who_stand_for_different_numbers():
    group = torch.arange(16_000) % 8  # as many of each group
    p = even_probabilities(group, noise=0.4).softmax(1)
    assert (shares(p)[0] - 1 / 8).abs().max() < 0.01
    assert (shares(p, weights=5 * TRUE[group])[0] - TRUE).abs().max() < 0.01


def test_shares_refuses_to_stop_early():
    p = even_probabilities(torch.arange(80) % 8, noise=1).softmax(1)
    with pytest.raises(RuntimeError, match="still changing after 3 steps"):
        shares(p, most=3)


def test_held_out_people_are_not_in_their_classifiers_training(monkeypatch):
    # Groups given at random, so only a classifier trained on a person can know theirs.
    torch.manual_seed(0)
    group = (torch.arange(80) % 8)[torch.randperm(80)]
    person = torch.arange(80).repeat_interleave(3)
    x = torch.randn(80, 200)[person] + 0.1 * torch.randn(240, 200)
    trained_on = by_person(train(x, person, group, torch.ones(80), 0.01)(x), person)
    assert right(trained_on, group)["group"] == 80
    drawn = []
    monkeypatch.setattr(
        training_groups, "train", lambda *args: drawn.append(args[3]) or train(*args)
    )
    assert right(held_out(x, person, group, folds=5, l2=0.01), group)["group"] < 25
    # Each classifier is trained on 8 of the 10 people in every group.
    assert [torch.bincount(group, d).tolist() for d in drawn] == [[8] * 8] * 5


def test_right_counts_groups_ethnicities_and_genders():
    folders = list(bfw.GROUPS)
    ours = ["asian_males", "asian_males", "asian_males", "white_females"]
    guesses = ["asian_males", "asian_females", "black_males", "black_females"]
    group, guess = (torch.tensor([folders.index(f) for f in names]) for names in (ours, guesses))
    assert right(torch.eye(8)[guess], group) == {
        "people": 4,
        "group": 1,
        "ethnicity": 2,
        "gender": 3,
    }


def test_the_reports_intervals_are_the_middle_95_percent():
    even, right_ones = [1 / 8] * 8, {"people": 8, "group": 6, "ethnicity": 7, "gender": 8}
    resampled = [[k / 1000] * 8 for k in range(1001)]
    summary = {
        "groups": list(bfw.GROUPS.values()),
        "training people": 1234,
        "training photos": 5678,
    }
    summary |= {"people": even, "photos": even, "recovered": even, "held out": right_ones}
    summary |= {"in both": right_ones, "resamples": {"people": resampled, "photos": resampled}}
    text = training_groups.report(summary)
    for name in bfw.GROUPS.values():
        assert f"| {name} | 12.5% | 2.5% to 97.5% | 12.5% | 2.5% to 97.5% |" in text


class Faces(TensorDataset):
    """A stand-in for BFW or for a split of CASIA: photos, and whose each is."""

    def __init__(self, photos, whose):
        super().__init__(photos, torch.zeros(len(photos)))
        self.people = self.labels = np.array(whose)


class Colours(torch.nn.Module):
    """A stand-in for Features: the mean colour of each quarter of the photo."""

    def forward(self, x):
        return F.adaptive_avg_pool2d(x, 2).flatten(1)


def photos_of(people, n_photos, seed):
    """n_photos[k] photos of each person k, 2 x 2 pixels, near their colours, people (P, 12)."""
    noise = torch.randn(int(n_photos.sum()), 12, generator=torch.Generator().manual_seed(seed))
    pixels = people.repeat_interleave(n_photos, 0) + 6 * noise
    return pixels.view(-1, 3, 2, 2).clamp(0, 255).byte()


N, SPLITS = 12, ("train", "val", "test")  # BFW's people in each group, and CASIA's splits
IN_CASIA = {"white_males/n03": "train", "black_females/n01": "val", "asian_males/n10": "test"}


@pytest.fixture
def small(tmp_path, monkeypatch):
    """A config for run(), whose stand-ins for BFW and CASIA have people near their group's colours.
    Returns it with each training person's group and number of photos.

    IN_CASIA are BFW's people who are also in a split of CASIA. One photo of a White woman is
    doubtful: it shows somebody with another group's colours."""
    generator = torch.Generator().manual_seed(1)
    centres = torch.rand(8, 12, generator=generator) * 160 + 48

    def people_in(group):
        return centres[group] + 25 * torch.randn(len(group), 12, generator=generator)

    folders = list(bfw.GROUPS)
    names = [f"{folder}/n{k:02}" for folder in folders for k in range(N)]
    colours = people_in(torch.arange(8).repeat_interleave(N))
    faces = photos_of(colours, torch.full((8 * N,), 4), seed=2)
    doubtful = torch.zeros(len(faces), dtype=torch.bool)
    doubtful[4 * names.index("white_females/n05")] = True
    faces[doubtful] = faces[4 * names.index("asian_females/n05")].clone()
    read = Faces(faces, np.repeat(names, 4))

    of_group = torch.tensor([90, 60, 14, 12, 8, 7, 5, 4])
    group = torch.arange(8).repeat_interleave(of_group)
    n_photos = 4 + 4 * (group % 2) + torch.arange(len(group)) % 3  # women have more
    training = people_in(group)
    training[0] = colours[names.index("white_males/n03")]
    casia = {"train": Faces(photos_of(training, n_photos, 3), np.repeat(range(200), n_photos))}
    for split in ("val", "test"):
        people = people_in(torch.tensor([6, 1]))  # the second is the one in BFW
        people[1] = colours[names.index({s: name for name, s in IN_CASIA.items()}[split])]
        whose = np.repeat([0, 1], 5)
        casia[split] = Faces(photos_of(people, torch.tensor([5, 5]), 4), whose)
    nearest = {name: [0.2, "val", 0] for name in names}
    nearest |= {name: [0.9, split, int(split != "train")] for name, split in IN_CASIA.items()}

    monkeypatch.setattr(training_groups, "BFW", lambda archive: read)
    monkeypatch.setattr(training_groups, "download", lambda cfg: None)
    monkeypatch.setattr(training_groups, "dataset", lambda cfg, split: casia[split])
    monkeypatch.setattr(training_groups, "Features", Colours)
    out = tmp_path / "out"
    out.mkdir()
    saved = {"people": read.people.tolist(), "doubtful": doubtful, "nearest": nearest}
    torch.save(saved, out / bfw.SAVED)
    ev = {"batch_size": 64, "num_workers": 0, "per_identity": 6, "face_seed": 0}
    ev |= {"bfw": {"same_person": 0.6}, "training_groups": {"l2": 0.01, "folds": 3}}
    ev["training_groups"]["n_resamples"] = 5
    return OmegaConf.create({"eval": ev, "out_dir": str(out)}), group, n_photos


def test_run_end_to_end(small, monkeypatch):
    cfg, group, n_photos = small
    calls, fit = [], training_groups.train

    def recorded(x, person, of, drawn, l2):
        calls.append((len(x), drawn.cpu()))
        return fit(x, person, of, drawn, l2)

    monkeypatch.setattr(training_groups, "train", recorded)
    summary = training_groups.run(cfg)

    # Every classifier is trained without the doubtful photo.
    assert {n for n, _ in calls} == {8 * N * 4 - 1}
    drawn = torch.stack([d for _, d in calls])  # its people are in the order of their names
    of_group = drawn.view(-1, 8, N).sum(2)
    folds, both, everyone, resampled = drawn[:3], drawn[3], drawn[4], drawn[5:]
    assert (folds.sum(0) == 2).all() and (of_group[:3] == N * 2 / 3).all()
    names = [f"{folder}/n{k:02}" for folder in sorted(bfw.GROUPS) for k in range(N)]
    assert {name: int(n) for name, n in zip(names, both, strict=True)} == {
        name: int(name not in IN_CASIA) for name in names
    }
    assert (everyone == 1).all()
    assert len(resampled) == 5 and (of_group[5:] == N).all() and resampled.max() > 1

    people = torch.bincount(group) / len(group)
    photos = torch.bincount(group, n_photos.double()) / n_photos.sum()
    assert (people - photos).abs().max() > 0.05
    np.testing.assert_allclose(summary["people"], people, atol=0.015)
    np.testing.assert_allclose(summary["photos"], photos, atol=0.015)
    np.testing.assert_allclose(summary["recovered"], summary["people"], atol=0.015)
    assert summary["training people"] == 200 and summary["training photos"] == n_photos.sum()
    assert summary["held out"]["people"] == 8 * N and summary["held out"]["group"] >= 8 * N - 3
    assert summary["in both"] == {"people": 3, "group": 3, "ethnicity": 3, "gender": 3}
    for key in ("people", "photos"):
        again = np.array(summary["resamples"][key])
        assert again.shape == (5, 8) and np.ptp(again, axis=0).max() > 0
        np.testing.assert_allclose(again.mean(0), summary[key], atol=0.02)

    text = (Path(cfg.out_dir) / "training_groups.md").read_text()
    low, high = np.quantile(np.array(summary["resamples"]["photos"])[:, 1], [0.025, 0.975])
    assert f" | {summary['photos'][1]:.1%} | {low:.1%} to {high:.1%} |" in text
    assert "| White women | " in text and "Of the 3 people also in CASIA-WebFace" in text
    # Only totals are saved: nothing with one value for each training person.
    written = json.loads((Path(cfg.out_dir) / "training_groups.json").read_text())
    assert written == summary

    def longest(value):
        inside = value.values() if isinstance(value, dict) else value
        nested = [longest(v) for v in inside if isinstance(v, (dict, list))]
        return max([len(value), *nested])

    assert longest(summary) < 20


def test_run_refuses_the_embeddings_of_other_photos(small):
    cfg = small[0]
    path = Path(cfg.out_dir) / bfw.SAVED
    saved = torch.load(path, weights_only=True)
    torch.save({**saved, "people": saved["people"][1:]}, path)
    with pytest.raises(SystemExit, match="other photos"):
        training_groups.run(cfg)
