"""From an ordinary photo to an embedding, as a camera needs: find the face, align it,
embed it. The training and test photos came already aligned; photos from a camera don't.

  1. detect: InsightFace's SCRFD-500M detector finds the face, and its eyes, nose tip and mouth
     corners;
  2. align: the photo is rotated, scaled and shifted so those five points land where the
     detector finds them in aligned training photos (template), giving a 112 x 112 face. Not
     InsightFace's template itself: this detector places the points slightly differently from
     the one that aligned the training photos, so aligning its points to that template would
     stretch faces;
  3. embed: fp32.onnx or int8.onnx gives the face's embedding; it is flagged unsure if it lies
     near the unsure direction;
  4. two faces are compared by the cosine of their embeddings, at a threshold set on val.

Used by webcam.py, and in JavaScript by the web page demo_page.py builds.
"""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from omegaconf import DictConfig
from PIL import Image

from face_verif_gen.evaluate import dataset
from face_verif_gen.fixes import unsure_direction

# Where InsightFace's alignment puts the five points in a 112 x 112 photo, in the order the
# detector gives them: the eye on the photo's left, the other eye, the nose tip, then the mouth
# corners left to right.
TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)
FACE_SIZE = 112
DETECTOR_SIZE = 640  # the detector sees the photo shrunk to fit a 640 x 640 square
STRIDES = (8, 16, 32)  # pixels between the detector's grid points, for each of its three grids
ANCHORS = 2  # guesses per grid point
FARS = ("0.001", "0.0001")


def warp(image: Image.Image, matrix: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """image moved by matrix, a 2 x 3 affine map from image to output coordinates, onto a black
    picture of size (width, height). Bilinear, with pixel centres at k + 0.5: as a browser's
    canvas draws, so the page and this module see the same pixels."""
    inverse = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))[:2]
    return image.transform(
        size, Image.AFFINE, inverse.ravel().tolist(), Image.BILINEAR, fillcolor=0
    )


def halve(image: Image.Image) -> Image.Image:
    """image at half the width and height, each pixel the mean of a 2 x 2 block. Shrinking in
    halves, then by at most 2 with warp, avoids the jagged result of one large bilinear shrink."""
    width, height = image.size[0] // 2, image.size[1] // 2
    return image.crop((0, 0, 2 * width, 2 * height)).reduce(2)


def detector_input(image: Image.Image) -> tuple[np.ndarray, float]:
    """image halved until no side exceeds twice DETECTOR_SIZE, then shrunk to fit the
    DETECTOR_SIZE square at its top left, black elsewhere, scaled as the detector was trained:
    (1, 3, DETECTOR_SIZE, DETECTOR_SIZE), (pixel - 127.5) / 128. Also the factor from the
    original's coordinates to the square's."""
    factor = 1.0
    while max(image.size) > 2 * DETECTOR_SIZE:
        image = halve(image)
        factor /= 2
    scale = DETECTOR_SIZE / max(image.size)
    square = warp(image, np.array([[scale, 0, 0], [0, scale, 0]]), (DETECTOR_SIZE,) * 2)
    pixels = (np.asarray(square, dtype=np.float32) - 127.5) / 128
    return pixels.transpose(2, 0, 1)[None], factor * scale


def best_face(outputs: list[np.ndarray]) -> tuple[float, np.ndarray]:
    """The detector's highest-scoring guess: its score, and its five points (5, 2) in the
    detector's square. Each grid point at (x, y) guesses each point as (x, y) plus an offset
    given in units of the grid's stride."""
    best_score, best_points = -1.0, None
    for k, stride in enumerate(STRIDES):
        scores = outputs[k][:, 0]
        i = int(scores.argmax())
        if scores[i] <= best_score:
            continue
        cells = DETECTOR_SIZE // stride
        cell = i // ANCHORS
        centre = np.array([cell % cells, cell // cells], dtype=np.float64) * stride
        offsets = outputs[k + 2 * len(STRIDES)][i].reshape(5, 2) * stride
        best_score, best_points = float(scores[i]), centre + offsets
    return best_score, best_points


def detect(session: ort.InferenceSession, image: Image.Image) -> tuple[float, np.ndarray]:
    """The most confident face in image: its score from 0 to 1, and its five points (5, 2) in
    image's pixel coordinates."""
    pixels, scale = detector_input(image)
    outputs = session.run(None, {session.get_inputs()[0].name: pixels})
    score, points = best_face(outputs)
    return score, points / scale


def similarity(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The rotation, single scale and shift that moves the points source (n, 2) closest to
    target (n, 2), least squares, as a 2 x 3 affine matrix [[a, -b, x], [b, a, y]]."""
    s, t = source - source.mean(0), target - target.mean(0)
    spread = (s**2).sum()
    a = (s * t).sum() / spread
    b = (s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]).sum() / spread
    turn = np.array([[a, -b], [b, a]])
    shift = target.mean(0) - turn @ source.mean(0)
    return np.hstack([turn, shift[:, None]])


def align(image: Image.Image, points: np.ndarray, template: np.ndarray) -> Image.Image:
    """The FACE_SIZE square face whose five points are points (5, 2) in image, moved as near
    template (5, 2) as a rotation, scale and shift can. image is first halved while the face
    would shrink by more than 2."""
    matrix = similarity(points, template)
    scale = float(np.hypot(*matrix[:, 0]))
    while scale < 0.5 and min(image.size) >= 2:
        image = halve(image)
        matrix[:, :2] *= 2
        scale *= 2
    return warp(image, matrix, (FACE_SIZE, FACE_SIZE))


def embed(session: ort.InferenceSession, faces: list[Image.Image]) -> np.ndarray:
    """Each FACE_SIZE square face's embedding (n, d), unit length, from an exported model."""
    pixels = np.stack([np.asarray(face, dtype=np.float32) for face in faces])
    pixels = (pixels / 127.5 - 1).transpose(0, 3, 1, 2)  # model.preprocess: [-1, 1], channels first
    embeddings = session.run(None, {session.get_inputs()[0].name: pixels})[0]
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def from_pack(pc: DictConfig, member: str, expected: str) -> Path:
    """One file of InsightFace's buffalo_s pack, downloaded the first time. Its sha256 must be
    expected."""
    path = Path(pc.detector_cache) / member
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        archive = path.parent / Path(pc.detector_url).name
        if not archive.exists():
            print(f"downloading {pc.detector_url}")
            urllib.request.urlretrieve(pc.detector_url, archive)
        if sha256(archive) != pc.detector_archive_sha256:
            raise SystemExit(f"{archive} isn't the file expected: delete it and run again")
        with zipfile.ZipFile(archive) as zf:
            path.write_bytes(zf.read(member))
    if sha256(path) != expected:
        raise SystemExit(f"{path} isn't the file expected: delete it and run again")
    return path


def detector(pc: DictConfig) -> Path:
    """The face detector's file."""
    return from_pack(pc, pc.detector_member, pc.detector_sha256)


def model_settings(results: Path) -> dict:
    """One model's unsure direction and cutoff and its unsure-rule thresholds, all set on val
    by evaluate.py, from the folder holding its results_val.json and embeddings_val.pt."""
    found = json.loads((results / "results_val.json").read_text())
    saved = torch.load(results / "embeddings_val.pt", weights_only=True)
    return {
        "unsure direction": unsure_direction(saved["train ruined"]).tolist(),
        "unsure cutoff": found["unsure cutoff"],
        "thresholds": {far: found[f"unsure rule: threshold at FAR {far}"] for far in FARS},
    }


def scene(face: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, np.ndarray]:
    """face pasted onto a grey 960 x 720 picture, 2 to 4 times larger, turned up to 20 degrees
    and placed at random; and the 2 x 3 matrix that pasted it."""
    scale, angle = rng.uniform(2, 4), np.deg2rad(rng.uniform(-20, 20))
    turn = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    centre = np.array([rng.uniform(250, 710), rng.uniform(220, 500)])
    matrix = np.hstack([turn, (centre - turn @ np.full(2, FACE_SIZE / 2))[:, None]])
    pasted = warp(face.convert("RGBA"), matrix, (960, 720))
    picture = Image.new("RGB", (960, 720), (128, 128, 128))
    picture.paste(pasted, mask=pasted.getchannel("A"))
    return picture, matrix


def unpaste(points: np.ndarray, paste: np.ndarray) -> np.ndarray:
    """points (n, 2) in a scene, moved back into the frame of the face scene pasted."""
    back = np.linalg.inv(np.vstack([paste, [0, 0, 1]]))[:2]
    return points @ back[:, :2].T + back[:, 2]


def detector_template(
    session: ort.InferenceSession, faces, rng: np.random.Generator, threshold: float
) -> np.ndarray:
    """Where the detector puts the five points on faces already aligned (FACE_SIZE square PIL
    images), in their frame: the median over faces, each pasted into a scene first so the
    detector sees a face of a size it finds in photos. Faces it scores under threshold are
    left out."""
    found = []
    for face in faces:
        picture, paste = scene(face, rng)
        score, points = detect(session, picture)
        if score >= threshold:
            found.append(unpaste(points, paste))
    return np.median(found, axis=0)


def misalignment(points: np.ndarray, paste: np.ndarray, template: np.ndarray) -> float:
    """How far align moves the pasted face from where it was: the largest shift, in pixels of
    the FACE_SIZE square, of its corners and centre, after pasting and aligning to template."""
    both = np.vstack([similarity(points, template), [0, 0, 1]]) @ np.vstack([paste, [0, 0, 1]])
    spots = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]]) * FACE_SIZE
    return float(np.abs(spots @ both[:2, :2].T + both[:2, 2] - spots).max())


def models(pc: DictConfig) -> dict[str, tuple[Path, Path]]:
    """Each model's ONNX file, and the folder holding its val results (results_val.json and
    embeddings_val.pt): fp32's from evaluating the PyTorch model, int8's from evaluating
    int8.onnx."""
    run = Path(pc.run)
    return {
        "fp32": (run / pc.edge / "fp32.onnx", run / "eval-val"),
        "int8": (run / pc.edge / "int8.onnx", run / pc.edge / "eval-val"),
    }


def alignment_template(cfg: DictConfig) -> np.ndarray:
    """Where the detector puts the five points on cfg.pipeline.template_photos aligned training
    photos (detector_template). Measured once, then kept in cfg.pipeline.detector_cache."""
    pc = cfg.pipeline
    path = Path(pc.detector_cache) / "template.json"
    made_from = {
        "detector": pc.detector_sha256,
        "photos": pc.template_photos,
        "seed": pc.template_seed,
        "threshold": pc.detector_threshold,
    }
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["made from"] == made_from:
            return np.array(saved["template"])
    session = ort.InferenceSession(str(detector(pc)), providers=["CPUExecutionProvider"])
    train = dataset(cfg, "train")
    rng = np.random.default_rng(pc.template_seed)
    faces = (
        Image.fromarray(train[int(i)][0].permute(1, 2, 0).numpy())
        for i in rng.choice(len(train), pc.template_photos, replace=False)
    )
    found = detector_template(session, faces, rng, pc.detector_threshold)
    path.write_text(json.dumps({"made from": made_from, "template": found.tolist()}, indent=1))
    return found
