"""pipeline.py: finding, aligning and embedding a face in an ordinary photo."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from face_verif_gen import pipeline
from face_verif_gen.benchmarks import load_bin

REPO = Path(__file__).resolve().parents[1]
with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
    CFG = compose(config_name="config")
DETECTOR = REPO / CFG.pipeline.detector_cache / CFG.pipeline.detector_member
LFW = REPO / CFG.eval.benchmarks.root / "lfw.bin"


def test_from_pack_refuses_a_file_that_is_not_the_one_expected(tmp_path):
    pack = tmp_path / "pack.zip"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("model.onnx", b"weights")

    def settings(cache: str, archive_sha256: str):
        return OmegaConf.create(
            {
                "detector_url": pack.as_uri(),
                "detector_archive_sha256": archive_sha256,
                "detector_cache": str(tmp_path / cache),
            }
        )

    right = hashlib.sha256(b"weights").hexdigest()
    good = settings("good", pipeline.sha256(pack))
    assert pipeline.from_pack(good, "model.onnx", right).read_bytes() == b"weights"
    with pytest.raises(SystemExit):  # the pack isn't the one expected
        pipeline.from_pack(settings("bad", "0" * 64), "model.onnx", right)
    (tmp_path / "good" / "model.onnx").write_bytes(b"changed")
    with pytest.raises(SystemExit):  # the file has changed since it was taken from the pack
        pipeline.from_pack(good, "model.onnx", right)


def test_similarity_recovers_a_known_move():
    rng = np.random.default_rng(0)
    points = rng.uniform(0, 100, (5, 2))
    angle, scale, shift = 0.3, 1.7, np.array([12.0, -4.0])
    turn = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    found = pipeline.similarity(points, points @ turn.T + shift)
    assert np.allclose(found, np.hstack([turn, shift[:, None]]))


def test_warp_puts_pixel_centres_at_half_pixels():
    # Doubling a row's width: output pixel 1's centre, 1.5, comes from input position 0.75,
    # a quarter of the way from pixel 0's centre (0.5) to pixel 1's. A browser canvas does the
    # same, which is why the page and pipeline.py see the same pixels.
    row = np.array([[0, 100, 200, 250]], np.uint8)
    image = Image.fromarray(np.stack([row.repeat(3, 0)] * 3, -1))
    doubled = pipeline.warp(image, np.array([[2.0, 0, 0], [0, 1, 0]]), (8, 3))
    assert np.asarray(doubled)[1, 1:7, 0].tolist() == [25, 75, 125, 175, 212, 237]


def test_halve_averages_two_by_two_blocks():
    pixels = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    halved = np.asarray(pipeline.halve(Image.fromarray(pixels[:, :, :1].repeat(3, -1))))
    blocks = pixels[:, :, 0].reshape(2, 2, 3, 2).mean(axis=(1, 3))
    assert halved.shape == (2, 3, 3)
    assert np.abs(halved[:, :, 0] - blocks).max() <= 0.5


def test_best_face_reads_the_highest_scoring_grid_point():
    outputs = [
        np.zeros(((pipeline.DETECTOR_SIZE // s) ** 2 * pipeline.ANCHORS, n), np.float32)
        for n in (1, 4, 10)
        for s in pipeline.STRIDES
    ]
    cells = pipeline.DETECTOR_SIZE // 16
    i = (3 * cells + 7) * pipeline.ANCHORS + 1  # stride 16's grid point at column 7, row 3
    outputs[1][i, 0] = 0.9
    outputs[1 + 2 * len(pipeline.STRIDES)][i] = np.arange(10) / 10
    score, points = pipeline.best_face(outputs)
    assert score == pytest.approx(0.9)
    assert np.allclose(points, np.array([7, 3]) * 16 + np.arange(10).reshape(5, 2) / 10 * 16)


def test_aligning_points_already_on_the_template_moves_nothing():
    rng = np.random.default_rng(1)
    y, x = np.mgrid[:112, :112]
    smooth = 128 + 100 * np.sin(x / 7) * np.cos(
        y / 9
    )  # resampling blurs fine detail; faces have little
    face = Image.fromarray(np.stack([smooth] * 3, -1).astype(np.uint8))
    picture, paste = pipeline.scene(face, rng)
    points = pipeline.TEMPLATE @ paste[:, :2].T + paste[:, 2]
    assert np.allclose(pipeline.unpaste(points, paste), pipeline.TEMPLATE)
    assert pipeline.misalignment(points, paste, pipeline.TEMPLATE) < 1e-9
    aligned = np.asarray(pipeline.align(picture, points, pipeline.TEMPLATE), dtype=float)
    # Not identical: the face was enlarged then shrunk back, each time with bilinear sampling.
    inner = slice(8, -8)  # the edges blend with the grey around the pasted face
    difference = np.abs(aligned - np.asarray(face, dtype=float))[inner, inner]
    assert difference.mean() < 2


@pytest.mark.skipif(
    not (DETECTOR.exists() and LFW.exists()), reason="needs the detector and lfw.bin"
)
def test_detect_finds_a_pasted_face_near_where_it_was_pasted():
    session = ort.InferenceSession(str(DETECTOR), providers=["CPUExecutionProvider"])
    images, _ = load_bin(LFW)
    rng = np.random.default_rng(2)
    for i in (0, 1, 2):
        face = Image.fromarray(images[i].permute(1, 2, 0).numpy())
        picture, paste = pipeline.scene(face, rng)
        score, points = pipeline.detect(session, picture)
        assert score >= CFG.pipeline.detector_threshold
        assert pipeline.misalignment(points, paste, pipeline.TEMPLATE) < 15  # pixels of 112
