"""IResNet-18 ArcFace on public-domain NASA photos of two astronauts, at three stages: as trained;
with cohort normalisation; and retrained with generated photos of turned heads (M7), also with
cohort normalisation.

CASIA-WebFace's faces can't be published, so these photos show what the test numbers look like on
faces that can. They were chosen before any was scored, from Wikimedia Commons' photos of Sally
Ride and Judith Resnik: the detector's best face is hers, its eyes are at least 20 pixels apart in
a copy 1,280 pixels wide, nothing covers it, and no shot is used twice. Every pair is scored by
three runs per stage, each at its own val threshold.

Writes to out_dir: nasa_photos.json, nasa_photos.md (pairs accepted at each stage, and each
portrait against her other photos), nasa_photos.jpg (the portraits at the last two stages)
and faces/ (the aligned faces).

  uv run python -m face_verif_gen.nasa_photos out_dir=outputs/readme
"""

import itertools
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import hydra
import matplotlib
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from PIL import Image

from face_verif_gen.evaluate import load_model
from face_verif_gen.fixes import cohort_normalisation, cohort_stats
from face_verif_gen.model import preprocess
from face_verif_gen.pipeline import align, alignment_template, detect, detector
from face_verif_gen.pose import head_pose, load_sixdrepnet
from face_verif_gen.readme_figures import INK, QUIET, STYLE, heading
from face_verif_gen.tags import pose_weights

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  after choosing the backend that needs no display

COMMONS = "https://commons.wikimedia.org/wiki/"
WIDTH = 1280  # pixels: the copies downloaded
LEWIS = (
    "JUDITH RESNICK - LADY ASTRONAUT FOR SPACE SHUTTLE - DURING VISIT TO NASA LEWIS RESEARCH "
    "CENTER - NARA - {}.jpg"
)
GIANT_STEP = "CELEBRATION OF ONE GIANT STEP . . . - ASTRONAUT JUDITH A RESNICK - NARA - {}.jpg"
PHOTOS = {  # each person's official portrait, then her other photos, by Commons file name
    "Sally Ride": [
        "Sally Ride 1979.jpg",
        "Sally Ride (1984).jpg",
        "Astronaut Sally K. Ride, STS-7 mission specialist, in a T-38 jet.jpg",
        "Dr. Sally Ride in Space Shuttle cockpit on mission STS-7 (1983) with three levitating "
        "calculators HP-41C.jpg",
        "Ride on the Flight Deck - GPN-2000-001083.jpg",
        "Ride on the Middeck - GPN-2000-001081.jpg",
        "S07-02-007 - STS-007 - Mission Specialist (MS) Ride on aft flight deck - DPLA - "
        "afdb730fcf3edd3517094609e507e141.jpg",
        "S07-02-031 - STS-007 - Mission Specialist (MS) Ride on aft flight deck - DPLA - "
        "81b5e65484920e048f1da80d496237c2.jpg",
        "STS-7 - Sally Ride, first American woman in space, during STS-7 mission (s07-31-1603).jpg",
        "Sally Ride, America's first woman astronaut communicates with ground controllers from "
        "the flight deck - NARA - 541940.jpg",
    ],
    "Judith Resnik": [
        "Judith A. Resnik, official portrait.jpg",
        GIANT_STEP.format(17474454),
        GIANT_STEP.format(17474486),
        *(LEWIS.format(n) for n in (17472560, 17472561, 17472562, 17472589, 17472590, 17472594)),
        "Judy Resnik (17126382249).jpg",
        "View of Mission Specialist Judith Resnik on the middeck - Flickr - NASA on The "
        "Commons.jpg",
    ],
}
# Each stage: its name, the arm of M7 its runs come from, and how pairs are scored.
STAGES = (
    ("As trained", "baseline", "as is"),
    ("With cohort normalisation", "baseline", "cohort normalisation"),
    ("Retrained with generated turned heads", "turned-generated", "cohort normalisation"),
)
ROWS = {  # the stages the figure shows, and its names for them
    "With cohort normalisation": "Without added photos",
    "Retrained with generated turned heads": "With generated\nturned heads",
}
FARS = ("0.0001", "1e-05")
PORTRAIT_FAR = "0.0001"  # for the portraits' table and figure: the FAR M7 compares its arms at
TURN_CUTS = (0, 20, 40, 180)  # degrees of head turn difference
SAME, DIFFERENT = "#1b7a1b", "#a85400"  # the web demo's


def page(name: str) -> str:
    return COMMONS + "File:" + urllib.parse.quote(name.replace(" ", "_"))


def download(name: str, folder: Path) -> Path:
    """The photo, WIDTH pixels wide (or its own width if smaller), fetched the first time."""
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        url = f"{COMMONS}Special:Redirect/file/{urllib.parse.quote(name)}?width={WIDTH}"
        request = urllib.request.Request(url, headers={"User-Agent": "face-photo-download/1.0"})
        path.write_bytes(urllib.request.urlopen(request, timeout=60).read())
        time.sleep(2)  # Commons turns away clients that ask faster
    return path


def pair_scores(emb: torch.Tensor, cohort: torch.Tensor, fix: str, k: int) -> torch.Tensor:
    """Every photo's score with every other, (n, n)."""
    cosines = emb @ emb.T
    if fix == "as is":
        return cosines
    return cohort_normalisation(*cohort_stats(emb, cohort, k))(torch.arange(len(emb)), cosines)


def stage_scores(folders: list[str], fix: str, images: torch.Tensor, cfg: DictConfig) -> list[dict]:
    """Each run's scores for every pair of images, and its val thresholds."""
    found = []
    for folder in map(Path, folders):
        weights = folder / "model.pt"
        cfg.eval.weights = str(weights if weights.exists() else folder / "checkpoint.pt")
        with torch.inference_mode():
            emb = F.normalize(load_model(cfg).eval()(preprocess(images)).float(), dim=1)
        evaluation = folder / "eval-val"
        saved = torch.load(evaluation / "embeddings_val.pt", weights_only=True, map_location="cpu")
        results = json.loads((evaluation / "results_val.json").read_text())
        found.append(
            {
                "run": str(folder),
                "scores": pair_scores(emb, saved["cohort"], fix, cfg.eval.cohort_k).tolist(),
                "thresholds": {far: results[f"{fix}: threshold at FAR {far}"] for far in FARS},
            }
        )
    return found


def accepted(stage: list[dict], far: str) -> np.ndarray:
    """(runs, n, n): whether each run accepts each pair."""
    return np.array([np.array(run["scores"]) >= run["thresholds"][far] for run in stage])


def report(people: list[str], names: list[str], yaw: np.ndarray, stages: dict) -> str:
    i, j = np.array(list(itertools.combinations(range(len(people)), 2))).T
    same = np.array([people[a] == people[b] for a, b in zip(i, j, strict=True)])
    turn = np.abs(np.abs(yaw[i]) - np.abs(yaw[j]))  # as slices.py: left and right alike
    groups = {"Same person, all pairs": same}
    for low, high in itertools.pairwise(TURN_CUTS):
        label = f"{low}° or more" if high == TURN_CUTS[-1] else f"{low}° to {high}°"
        groups[f"Same person, head turns {label} apart"] = same & (turn >= low) & (turn < high)
    groups["Different people"] = ~same
    lines = ["# NASA photos", "", "Pairs accepted by each of the three runs."]
    for far in FARS:
        lines += ["", f"## Threshold for FAR {far}", "", "| Pairs | Number | "]
        lines[-1] += " | ".join(stages) + " |"
        lines.append("|---" * (len(stages) + 2) + "|")
        for label, group in groups.items():
            counts = [accepted(s, far)[:, i[group], j[group]].sum(1) for s in stages.values()]
            cells = " | ".join(", ".join(map(str, c)) for c in counts)
            lines.append(f"| {label} | {group.sum()} | {cells} |")
    far = PORTRAIT_FAR
    lines += ["", f"## Each portrait against her other photos, FAR {far}", ""]
    lines += [
        "| Photo | Head turn | " + " | ".join(stages) + " |",
        "|---" * (len(stages) + 2) + "|",
    ]
    for person in PHOTOS:
        portrait, *others = (k for k, p in enumerate(people) if p == person)
        for k in sorted(others, key=lambda k: abs(yaw[k])):
            counts = (accepted(s, far)[:, portrait, k].sum() for s in stages.values())
            cells = " | ".join(f"{c} of 3" for c in counts)
            title = names[k].removesuffix(".jpg")
            lines.append(f"| [{title}]({page(names[k])}) | {abs(yaw[k]):.0f}° | {cells} |")
    return "\n".join(lines) + "\n"


def draw(people: list[str], faces: list[Image.Image], yaw: np.ndarray, stages: dict, out: Path):
    """Each portrait, her other photos in order of head turn, and under each photo one mark per run
    and stage: whether the run accepts the photo and the portrait as the same person."""
    far, columns = PORTRAIT_FAR, max(len(names) for names in PHOTOS.values())
    left, gap = 2.15, 0.35  # in face widths: room for the stages' names, and after the portrait
    fig, ax = plt.subplots(figsize=(12, 6.1))
    heading(fig, "Is each photo accepted as the same person as the portrait?")
    for block, person in enumerate(PHOTOS):
        top = block * 2.7
        portrait, *others = (k for k, p in enumerate(people) if p == person)
        others.sort(key=lambda k: abs(yaw[k]))
        ax.text(0, top - 0.1, person, fontsize=13, fontweight="bold", va="bottom", color=INK)
        places = [(portrait, left - 1.1)] + [(k, left + gap + n) for n, k in enumerate(others)]
        for k, x in places:
            ax.imshow(faces[k], extent=(x, x + 0.94, top + 0.94, top), interpolation="lanczos")
            label = "portrait" if k == portrait else f"turned {abs(yaw[k]):.0f}°"
            ax.text(x + 0.47, top + 1.0, label, ha="center", va="top", color=QUIET)
        for row, stage in enumerate(ROWS):
            runs, y = stages[stage], top + 1.42 + 0.42 * row
            ax.text(0, y, ROWS[stage], va="center", color=INK)
            for k, x in places[1:]:
                for run, yes in enumerate(accepted(runs, far)[:, portrait, k]):
                    ax.plot(
                        x + 0.47 + 0.24 * (run - 1),
                        y,
                        "o",
                        ms=8,
                        mew=1.6,
                        mec=SAME if yes else DIFFERENT,
                        mfc=SAME if yes else "white",
                    )
    ax.set_xlim(0, left + gap + columns - 1)
    ax.set_ylim(4.95, -0.45)
    ax.set_aspect("equal")
    ax.axis("off")
    marks = [
        Line2D([], [], marker="o", ls="", ms=8, mew=1.6, mec=c, mfc=f, label=text)
        for c, f, text in (
            (SAME, SAME, "accepted by one training run (correct)"),
            (DIFFERENT, "white", "rejected by one training run (wrong)"),
        )
    ]
    fig.legend(handles=marks, loc="lower center", ncols=2, frameon=False)
    fig.subplots_adjust(0.01, 0.05, 0.99, 0.94)
    fig.savefig(out / "nasa_photos.jpg", dpi=150, pil_kwargs={"quality": 90})
    plt.close(fig)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    out = Path(cfg.out_dir)
    (out / "faces").mkdir(parents=True, exist_ok=True)
    session = ort.InferenceSession(str(detector(cfg.pipeline)), providers=["CPUExecutionProvider"])
    template = alignment_template(cfg)
    people, names, faces = [], [], []
    for person, photos in PHOTOS.items():
        for n, name in enumerate(photos):
            image = Image.open(download(name, Path("data/nasa"))).convert("RGB")
            _, points = detect(session, image)
            face = align(image, points, template)
            face.save(out / "faces" / f"{person.split()[-1].lower()}_{n}.png")
            people.append(person)
            names.append(name)
            faces.append(face)
    images = torch.from_numpy(np.stack([np.asarray(f) for f in faces])).permute(0, 3, 1, 2)
    yaw = head_pose(load_sixdrepnet(pose_weights(cfg)).eval(), images)[:, 1].numpy()
    folders = {"baseline": cfg.gap.runs, **cfg.gap.arms}
    stages = {
        stage: stage_scores(list(folders[arm]), fix, images, cfg) for stage, arm, fix in STAGES
    }
    numbers = {"people": people, "photos": names, "yaw": yaw.tolist(), "stages": stages}
    (out / "nasa_photos.json").write_text(json.dumps(numbers))
    markdown = report(people, names, yaw, stages)
    (out / "nasa_photos.md").write_text(markdown)
    print(markdown)
    plt.rcParams.update(STYLE)
    draw(people, faces, yaw, stages, out)


if __name__ == "__main__":
    main()
