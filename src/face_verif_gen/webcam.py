"""Compares faces from the webcam with both models, fp32 and int8, on this computer only.

The window shows the camera, mirrored, with the five points of the face it finds. Keys:
  1, 2: keep the face in view as the first or second photo;
  q or Esc: quit.
Beside the camera: the two kept faces as the models see them (aligned, 112 x 112) and, for each
model, the cosine between them and its answer at FAR 1e-3 and 1e-4 with the unsure rule; the
cosine between the face in view and the first photo; and the time to embed one face.

Nothing leaves this computer. Faces and embeddings are held in memory only, never written to
disk, and the program won't start while it can reach a network: scripts/webcam.sh runs it in a
network namespace whose only device is a switched-off loopback.

pipeline.webcam.camera is a camera number, 0 for /dev/video0, or the path of a video file. A
video is played at its own speed in place of the camera, unmirrored, and the window closes when
it ends.

  bash scripts/webcam.sh                (pipeline.webcam.threads=6 to use every core)
  bash scripts/webcam.sh pipeline.webcam.camera=path/to/video.mp4
"""

import socket
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from PIL import Image

from face_verif_gen.pipeline import (
    FACE_SIZE,
    align,
    alignment_template,
    detect,
    detector,
    embed,
    model_settings,
    models,
)

FORMS = ("fp32", "int8")
WINDOW = "Face check: fp32 and int8"
VIEW_HEIGHT = 540  # the camera is shown this many pixels high
PANEL_WIDTH = 560
CROP = 2 * FACE_SIZE  # kept faces are shown at twice the size the models see
FAR_WORDS = {"0.001": "1 in 1,000", "0.0001": "1 in 10,000"}
NOTICE_SECONDS = 2
WHITE, GREY, GREEN, ORANGE = (235, 235, 235), (150, 150, 150), (90, 200, 90), (60, 160, 255)  # BGR


def network_devices() -> list[str]:
    """The network devices this process can use, other than loopback. if_nameindex asks the
    kernel about the process's own network namespace; /sys/class/net would list the host's."""
    return [name for _, name in socket.if_nameindex() if name != "lo"]


class VideoCamera:
    """A video file read the way a camera delivers frames. Each read returns the frame due at the
    time since the first read, so frames that fall due while the models run are skipped, as a
    camera's are."""

    def __init__(self, path: Path, clock=time.monotonic):
        self.video = cv2.VideoCapture(str(path))
        self.fps = self.video.get(cv2.CAP_PROP_FPS)
        self.clock = clock
        self.start: float | None = None
        self.index = -1  # the number of the frame last decoded, counted from 0
        self.frame: np.ndarray | None = None

    def isOpened(self) -> bool:
        return self.video.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        now = self.clock()
        if self.start is None:
            self.start = now
        due = int((now - self.start) * self.fps)
        if due > self.index:
            for _ in range(due - self.index):
                if not self.video.grab():
                    return False, None
            self.index = due
            self.frame = self.video.retrieve()[1]
        return True, self.frame

    def release(self) -> None:
        self.video.release()


@dataclass
class Face:
    """A face found in one camera frame: where, aligned, and as each model embeds it."""

    points: np.ndarray  # its five points (5, 2) in the frame
    aligned: Image.Image
    embeddings: dict[str, np.ndarray]
    unsure: dict[str, bool]
    times: dict[str, float]  # milliseconds each model took to embed it


def find(
    frame: np.ndarray, sessions: dict, settings: dict, template: np.ndarray, threshold: float
) -> Face | None:
    """The face in a BGR camera frame, embedded by each model; None if no face is found."""
    image = Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))
    score, points = detect(sessions["detector"], image)
    if score < threshold:
        return None
    aligned = align(image, points, template)
    embeddings, unsure, times = {}, {}, {}
    for form in FORMS:
        start = time.perf_counter()
        embeddings[form] = embed(sessions[form], [aligned])[0]
        times[form] = 1000 * (time.perf_counter() - start)
        s = settings[form]
        unsure[form] = float(embeddings[form] @ s["unsure direction"]) >= s["unsure cutoff"]
    return Face(points, aligned, embeddings, unsure, times)


def answer(a: Face, b: Face, form: str, threshold: float) -> str:
    """One model's answer for two faces at a threshold, with the unsure rule."""
    if a.unsure[form] or b.unsure[form]:
        return "unclear"
    return "same" if float(a.embeddings[form] @ b.embeddings[form]) >= threshold else "different"


def text(image: np.ndarray, words: str, x: int, y: int, colour=WHITE) -> None:
    cv2.putText(image, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)


def panel(
    kept: list, live: Face | None, settings: dict, times: dict, footer: list[str]
) -> np.ndarray:
    """The panel beside the camera: the kept faces, then each model's numbers."""
    out = np.full((VIEW_HEIGHT, PANEL_WIDTH, 3), 32, np.uint8)
    for k, face in enumerate(kept):
        x = 16 + k * (CROP + 16)
        text(out, f"Photo {k + 1} (press {k + 1})", x, 28)
        if face is None:
            cv2.rectangle(out, (x, 40), (x + CROP - 1, 40 + CROP - 1), GREY, 1)
        else:
            crop = np.asarray(face.aligned)[:, :, ::-1]
            out[40 : 40 + CROP, x : x + CROP] = cv2.resize(
                crop, (CROP, CROP), interpolation=cv2.INTER_NEAREST
            )

    y = 40 + CROP + 32

    def row(label: str, values: list[str], colours=(WHITE, WHITE)) -> None:
        nonlocal y
        text(out, label, 16, y)
        for value, colour, x in zip(values, colours, (330, 450), strict=True):
            text(out, value, x, y, colour)
        y += 26

    row("", ["FP32", "INT8"], (GREY, GREY))
    a, b = kept
    if a and b:
        row("Photo 1 vs 2: cosine", [f"{a.embeddings[f] @ b.embeddings[f]:.3f}" for f in FORMS])
        for far, words in FAR_WORDS.items():
            answers = [answer(a, b, f, settings[f]["thresholds"][far]) for f in FORMS]
            colours = [
                GREEN if s == "same" else ORANGE if s == "different" else GREY for s in answers
            ]
            row(f"  answer, FAR {words}", answers, colours)
    else:
        row("Photo 1 vs 2: cosine", ["-", "-"])
    in_view = [f"{live.embeddings[f] @ a.embeddings[f]:.3f}" if a and live else "-" for f in FORMS]
    row("In view vs photo 1: cosine", in_view)
    row(
        "Time to embed a face",
        [f"{np.median(times[f]):.1f} ms" if times[f] else "-" for f in FORMS],
    )
    for k, line in enumerate(reversed(footer)):
        text(out, line, 16, VIEW_HEIGHT - 16 - 24 * k, GREY)
    return out


def draw(frame: np.ndarray, live: Face | None, side: np.ndarray, mirror: bool = True) -> np.ndarray:
    """The window's picture: the camera, mirrored as a mirror shows a face unless mirror is
    False, with the five points of the face in view; then the panel."""
    height, width = frame.shape[:2]
    view = cv2.flip(frame, 1) if mirror else frame.copy()
    if live is not None:
        for x, y in live.points:
            centre = (round(width - x) if mirror else round(x), round(y))
            cv2.circle(view, centre, max(3, width // 250), GREEN, -1, cv2.LINE_AA)
    size = (round(width * VIEW_HEIGHT / height), VIEW_HEIGHT)
    return np.hstack([cv2.resize(view, size, interpolation=cv2.INTER_AREA), side])


def check_offline(required: bool) -> None:
    """Stops the program if it can reach a network and required is set."""
    devices = network_devices()
    if devices and required:
        raise SystemExit(
            f"This process can reach a network ({', '.join(devices)}), so it won't start. "
            "Run it with scripts/webcam.sh, which starts it with no network."
        )


def run(cfg: DictConfig) -> None:
    pc, wc = cfg.pipeline, cfg.pipeline.webcam
    check_offline(wc.require_offline)
    options = ort.SessionOptions()
    options.intra_op_num_threads = wc.threads
    options.inter_op_num_threads = 1
    files = models(pc)

    def session(path: Path) -> ort.InferenceSession:
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    sessions = {form: session(files[form][0]) for form in FORMS}
    sessions["detector"] = session(detector(pc))
    settings = {}
    for form in FORMS:
        s = model_settings(files[form][1])
        settings[form] = {**s, "unsure direction": np.array(s["unsure direction"])}
    template = alignment_template(cfg)

    video = isinstance(wc.camera, str)
    if video:
        camera = VideoCamera(Path(wc.camera))
        if not camera.isOpened():
            raise SystemExit(f"Can't open the video {wc.camera}.")
    else:
        camera = cv2.VideoCapture(wc.camera, cv2.CAP_V4L2)
        if not camera.isOpened():
            raise SystemExit(f"Can't open camera {wc.camera}.")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, wc.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, wc.height)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)

    kept: list[Face | None] = [None, None]
    times = {form: deque(maxlen=30) for form in FORMS}  # the last 30 faces' embedding times
    notice, notice_until = "", 0.0
    threads = f"{wc.threads} thread{'s' if wc.threads > 1 else ''} per model"
    try:
        while True:
            ok, frame = camera.read()
            if not ok and video:
                break  # the video has ended
            if not ok:
                raise SystemExit("The camera stopped sending frames.")
            start = time.perf_counter()
            live = find(frame, sessions, settings, template, pc.detector_threshold)
            if live is not None:
                for form in FORMS:
                    times[form].append(live.times[form])
            took = 1000 * (time.perf_counter() - start)
            status = notice if time.monotonic() < notice_until else f"Each frame: {took:.0f} ms"
            footer = [f"No network. {threads}. {status}", "1, 2: keep the face in view    q: quit"]
            side = panel(kept, live, settings, times, footer)
            cv2.imshow(WINDOW, draw(frame, live, side, mirror=not video))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("1"), ord("2")):
                if live is None:
                    notice, notice_until = (
                        "No face in view to keep",
                        time.monotonic() + NOTICE_SECONDS,
                    )
                else:
                    kept[key - ord("1")] = live
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    configs = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base="1.3"):
        cfg = compose(config_name="config", overrides=sys.argv[1:])
    run(cfg)


if __name__ == "__main__":
    main()
