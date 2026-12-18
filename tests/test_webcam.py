"""webcam.py: the offline guard, and finding, comparing and drawing faces without a camera."""

import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pytest
from hydra import compose, initialize_config_dir
from PIL import Image

from face_verif_gen import webcam
from face_verif_gen.benchmarks import load_bin
from face_verif_gen.pipeline import (
    alignment_template,
    detector,
    model_settings,
    models,
    scene,
)

REPO = Path(__file__).resolve().parents[1]
with initialize_config_dir(config_dir=str(REPO / "configs"), version_base="1.3"):
    CFG = compose(config_name="config")
PC = CFG.pipeline
FILES = models(PC)
DETECTOR = REPO / PC.detector_cache / PC.detector_member
TEMPLATE = REPO / PC.detector_cache / "template.json"
LFW = REPO / CFG.eval.benchmarks.root / "lfw.bin"
HAVE_MODELS = all(path.exists() for pair in FILES.values() for path in pair) and DETECTOR.exists()
ISOLATE = ["unshare", "--user", "--map-current-user", "--net"]


def namespace_refusal() -> str:
    """Why an ordinary user can't make a network namespace here, or "" if they can. Some systems
    forbid it, such as GitHub's Ubuntu runners; there webcam.sh stops before webcam.py starts."""
    if not shutil.which("unshare"):
        return "unshare isn't installed"
    probe = subprocess.run([*ISOLATE, "true"], capture_output=True, text=True)
    if probe.returncode == 0:
        return ""
    return probe.stderr.strip() or f"unshare exited with {probe.returncode}"


REFUSAL = namespace_refusal()


@pytest.mark.skipif(bool(REFUSAL), reason=f"can't make a network namespace: {REFUSAL}")
def test_a_new_network_namespace_has_no_network_devices():
    code = "from face_verif_gen.webcam import network_devices; print(network_devices())"
    found = subprocess.run(
        [*ISOLATE, sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert found.stdout.strip() == "[]"


@pytest.mark.skipif(not webcam.network_devices(), reason="this process has no network to refuse")
def test_refuses_to_start_with_a_network():
    # The check alone, never run(): if the check failed, run would open the camera.
    with pytest.raises(SystemExit, match="webcam.sh"):
        webcam.check_offline(required=True)
    webcam.check_offline(required=False)


def face(unsure: bool, vector: np.ndarray) -> webcam.Face:
    return webcam.Face(np.zeros((5, 2)), None, {"fp32": vector}, {"fp32": unsure}, {"fp32": 1.0})


def test_answer_uses_the_threshold_and_the_unsure_rule():
    a, b = np.array([1.0, 0.0]), np.array([0.6, 0.8])  # cosine 0.6
    assert webcam.answer(face(False, a), face(False, b), "fp32", 0.5) == "same"
    assert webcam.answer(face(False, a), face(False, b), "fp32", 0.7) == "different"
    assert webcam.answer(face(True, a), face(False, a), "fp32", 0.5) == "unclear"


@pytest.mark.skipif(
    not (HAVE_MODELS and TEMPLATE.exists() and LFW.exists()),
    reason="needs the run's models, the detector, its template and lfw.bin",
)
def test_finds_compares_and_draws_faces_from_frames():
    sessions = {
        f: ort.InferenceSession(str(FILES[f][0]), providers=["CPUExecutionProvider"])
        for f in webcam.FORMS
    }
    sessions["detector"] = ort.InferenceSession(
        str(detector(PC)), providers=["CPUExecutionProvider"]
    )
    settings = {}
    for f in webcam.FORMS:
        s = model_settings(FILES[f][1])
        settings[f] = {**s, "unsure direction": np.array(s["unsure direction"])}
    template = alignment_template(CFG)
    images, _ = load_bin(LFW)
    rng = np.random.default_rng(0)
    frames = [
        np.asarray(scene(Image.fromarray(images[i].permute(1, 2, 0).numpy()), rng)[0])[:, :, ::-1]
        for i in (0, 2)
    ]  # BGR, as the camera gives
    faces = [
        webcam.find(frame, sessions, settings, template, PC.detector_threshold) for frame in frames
    ]
    for found in faces:
        assert found is not None
        assert found.aligned.size == (112, 112)
        for f in webcam.FORMS:
            assert np.linalg.norm(found.embeddings[f]) == pytest.approx(1, abs=1e-5)
    # The same face kept twice is the same person to both models.
    for f in webcam.FORMS:
        assert webcam.answer(faces[0], faces[0], f, settings[f]["thresholds"]["0.0001"]) == "same"
    times = {f: deque([faces[0].times[f]]) for f in webcam.FORMS}
    side = webcam.panel([faces[0], None], faces[1], settings, times, ["a line"])
    assert side.shape == (webcam.VIEW_HEIGHT, webcam.PANEL_WIDTH, 3)
    window = webcam.draw(np.ascontiguousarray(frames[1]), faces[1], side)
    assert window.shape[0] == webcam.VIEW_HEIGHT


def test_a_video_plays_as_a_camera_would_send_it(tmp_path):
    # A video file only: a camera number would open the camera.
    path = tmp_path / "count.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for k in range(10):
        writer.write(np.full((48, 64, 3), 20 * k, np.uint8))  # frame k is all 20k
    writer.release()
    now = [100.0]
    camera = webcam.VideoCamera(path, clock=lambda: now[0])
    assert camera.isOpened()

    def shown() -> int:
        ok, frame = camera.read()
        assert ok
        return round(frame.mean() / 20)

    assert shown() == 0  # the first read starts the clock
    now[0] += 0.04
    assert shown() == 0  # frame 1 isn't due for 0.1 s
    now[0] += 0.31
    assert shown() == 3  # 0.35 s in, frames 1 and 2 were never read
    now[0] += 0.5
    assert shown() == 8
    now[0] += 0.3
    assert camera.read() == (False, None)  # past the last frame, 0.9 s
    camera.release()


def test_draw_mirrors_a_camera_but_not_a_video():
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[:, :8] = 255  # a white stripe on the left
    side = np.zeros((webcam.VIEW_HEIGHT, 10, 3), np.uint8)
    mirrored = webcam.draw(frame, None, side)
    plain = webcam.draw(frame, None, side, mirror=False)
    width = mirrored.shape[1] - 10
    assert mirrored[:, width - 5].mean() == 255 and mirrored[:, 5].mean() == 0
    assert plain[:, 5].mean() == 255 and plain[:, width - 5].mean() == 0
