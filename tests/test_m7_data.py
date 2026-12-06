"""m7_data.py's choices on small hand-made tables, and training on added photos."""

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from face_verif_gen.data import ExtraPhotos
from face_verif_gen.m7_data import (
    choose_generated,
    choose_real_turned,
    per_person_counts,
    references,
)

G = OmegaConf.create(
    {
        "per_person": 2,
        "min_turn": 35,
        "max_ordinary": 25,
        "min_identity": 0.5,
        "turned_min_yaw": 40,
        "seed": 0,
    }
)


def test_references_are_each_persons_least_turned_photos():
    tags = pd.DataFrame({"label": [0, 0, 0, 1, 1], "yaw": [30.0, -5.0, 10.0, -50.0, 60.0]})
    assert sorted(references(tags, 2).tolist()) == [1, 2, 3, 4]


def candidates(rows):
    return pd.DataFrame(rows, columns=["label", "arm", "yaw", "identity"])


def test_both_generated_arms_get_the_same_count_per_person():
    """Person 0 has 3 turned and 1 ordinary candidate that pass, so each arm gets 1. Person 1
    has 3 of each, capped at per_person = 2."""
    c = candidates(
        [
            (0, "turned-generated", 50, 0.9),
            (0, "turned-generated", -45, 0.9),
            (0, "turned-generated", 60, 0.9),
            (0, "ordinary-generated", 5, 0.9),
            (0, "ordinary-generated", 30, 0.9),  # too turned for ordinary
            (1, "turned-generated", 40, 0.9),
            (1, "turned-generated", 41, 0.9),
            (1, "turned-generated", 42, 0.9),
            (1, "ordinary-generated", 1, 0.9),
            (1, "ordinary-generated", 2, 0.9),
            (1, "ordinary-generated", 3, 0.9),
        ]
    )
    counts = per_person_counts(c, G)
    assert counts.to_dict() == {0: 1, 1: 2}
    chosen = choose_generated(c, counts, G)
    assert chosen.index.tolist() == [0, 3, 5, 6, 8, 9]  # the first passing, in candidate order


def test_checks_drop_unturned_and_unrecognisable_candidates():
    c = candidates(
        [
            (0, "turned-generated", 20, 0.9),  # not turned enough
            (0, "turned-generated", 50, 0.3),  # no longer the person
            (0, "turned-generated", -50, 0.9),
            (0, "ordinary-generated", 0, 0.4),  # no longer the person
            (0, "ordinary-generated", 0, 0.9),
        ]
    )
    counts = per_person_counts(c, G)
    assert choose_generated(c, counts, G).index.tolist() == [2, 4]


def test_real_turned_draws_each_persons_own_turned_photos_and_keeps_the_total():
    tags = pd.DataFrame({"label": [0, 0, 0, 1, 1, 2], "yaw": [50.0, -45.0, 0.0, 10.0, 0.0, 70.0]})
    counts = pd.Series({0: 3, 1: 2, 2: 1})  # person 1 has no turned photo
    rows = choose_real_turned(tags, counts, G)
    assert len(rows) == 6
    assert set(rows[:3]) <= {0, 1}  # person 0's turned photos
    assert rows[3] == 5  # person 2's
    assert set(rows[4:]) <= {0, 1, 5}  # person 1's two, from everyone's turned photos


def test_extra_photos_reads_its_arrays(tmp_path):
    images = np.arange(2 * 3 * 4 * 4, dtype=np.uint8).reshape(2, 3, 4, 4)
    np.save(tmp_path / "set_images.npy", images)
    np.save(tmp_path / "set_labels.npy", np.array([7, 3]))
    extra = ExtraPhotos(tmp_path / "set")
    image, label = extra[1]
    assert len(extra) == 2 and label == 3
    assert torch.equal(image, torch.from_numpy(images[1]))


def test_extra_photos_refuses_mismatched_arrays(tmp_path):
    np.save(tmp_path / "set_images.npy", np.zeros((2, 3, 4, 4), np.uint8))
    np.save(tmp_path / "set_labels.npy", np.array([1]))
    with pytest.raises(ValueError):
        ExtraPhotos(tmp_path / "set")
