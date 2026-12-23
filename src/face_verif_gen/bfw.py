"""Error rates by demographic group, on BFW (Balanced Faces in the Wild, Robinson et al., CVPR
Workshops 2020): 25 photos of each of 800 people, 100 people in each of eight groups.

Every run in cfg.compare.runs uses one threshold for everyone, as a deployed system does: its own,
set on val at each FAR in cfg.eval.bfw.far_targets, as trained and with each fix. Every pair of
photos within a group is scored.
  FAR: the share of the group's different-person pairs accepted;
  FNMR: the share of its same-person pairs rejected.
Each group's FAR is divided by the reference group's, and the reference group's FNMR is subtracted
from its FNMR, both on the mean of a combination's runs. The 95% intervals come from resampling
each group's people.

InsightFace's public model, trained on other photos, first finds what to leave out:
  people also in CASIA-WebFace, which this project's models were trained and tuned on;
  doubtful photos: those closer to another BFW person than to their own, which may be filed under
  the wrong name.
A difference counts if its interval excludes no difference and every run agrees on its direction,
both without the doubtful photos and with them (predictions.md, "BFW").

A run can also be a folder edge.py wrote, whose int8.onnx is then scored.

Writes <out_dir>/bfw.md and bfw.json, and embeddings.pt, for bfw_same_far.py and training_groups.py.

  uv run python -m face_verif_gen.bfw out_dir=outputs/bfw
  uv run python -m face_verif_gen.bfw "compare.runs=[<run>/edge-bn1-int16]" out_dir=outputs/bfw_int8
"""

import io
import itertools
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from numpy._core.multiarray import scalar
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

from face_verif_gen import compare, public_model
from face_verif_gen.benchmarks import ArrayUnpickler
from face_verif_gen.evaluate import EMBEDDING_SETTINGS, FIXES, dataset, load_model
from face_verif_gen.extras import MIN_ERRORS
from face_verif_gen.fixes import cohort_normalisation, cohort_stats, unsure_direction, unsure_rule
from face_verif_gen.onnx_model import OnnxModel
from face_verif_gen.pipeline import TEMPLATE, align, sha256
from face_verif_gen.robustness import weights_in
from face_verif_gen.verify import Score, cosine, embed, pick_faces

GROUPS = {  # BFW's folders, and the names used here
    "white_males": "White men",
    "white_females": "White women",
    "black_males": "Black men",
    "black_females": "Black women",
    "indian_males": "Indian men",
    "indian_females": "Indian women",
    "asian_males": "Asian men",
    "asian_females": "Asian women",
}
# In BFW's archive: the photos before cropping, and the faces its authors' detector found in them.
PHOTOS, FACES = "bfw-faces-noncrop.zip", "bfw-face-detections-table.pkl"
LANDMARKS = ("left_eye", "right_eye", "nose", "mouth_left", "mouth_right")  # in TEMPLATE's order
SETS = ("without doubtful photos", "all photos")  # the report shows the first
SAVED = "embeddings.pt"  # in out_dir: every photo's embeddings and what check_photos found
SCORINGS = dict(zip(FIXES, ("As trained", "Unsure rule", "Cohort normalisation"), strict=True))
MARKS = {"higher": "▲ ", "lower": "▼ ", None: ""}  # put before a difference that counts


class NumberUnpickler(ArrayUnpickler):
    """Unpickles NumPy numbers and Python's own types, and nothing else."""

    ALLOWED = {
        ("numpy.core.multiarray", "scalar"): scalar,  # as NumPy 1 named it
        ("numpy._core.multiarray", "scalar"): scalar,
        ("numpy", "dtype"): np.dtype,
    }


class BFW(Dataset):
    """BFW's photos aligned as the training photos were, as uint8 (3, 112, 112), each with 0 in
    place of a label. Photos in which its authors' detector found no face are left out, and the
    surest face is used where it found two.

    groups, people: each photo's folder in GROUPS, and its person as <folder>/<person>.
    """

    def __init__(self, archive: Path):
        with zipfile.ZipFile(archive) as files:
            faces = NumberUnpickler(io.BytesIO(files.read(FACES))).load()
            photos = zipfile.ZipFile(io.BytesIO(files.read(PHOTOS)))
        # The detections name a photo <folder>/<person>/<photo>; the archive, by a longer path.
        paths = {"/".join(path.split("/")[-3:]): path for path in photos.namelist()}
        names = sorted(name for name, found in faces.items() if found)
        surest = [max(faces[name], key=lambda face: face["confidence"]) for name in names]
        self.points = np.array(
            [[face["keypoints"][landmark] for landmark in LANDMARKS] for face in surest],
            dtype=np.float64,
        )
        self.jpegs = [photos.read(paths[name]) for name in names]
        self.groups = np.array([name.split("/")[0] for name in names])
        self.people = np.array([name.rsplit("/", 1)[0] for name in names])

    def __len__(self) -> int:
        return len(self.jpegs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        with Image.open(io.BytesIO(self.jpegs[i])) as photo:
            face = align(photo.convert("RGB"), self.points[i], TEMPLATE)
        return torch.from_numpy(np.array(face)).permute(2, 0, 1), 0


def download(cfg: DictConfig) -> Path:
    """BFW's archive, from its authors' link the first time."""
    b = cfg.eval.bfw
    path = Path(b.archive)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading BFW, 1.4 GB, from {b.url}")
        urllib.request.urlretrieve(b.url, path)
    if sha256(path) != b.sha256:
        raise SystemExit(f"{path} isn't the file expected: delete it and run again")
    return path


def person_means(emb: torch.Tensor, person: np.ndarray) -> torch.Tensor:
    """(P, d): the mean of each person's embeddings, scaled to unit length. person: whose each of
    emb's rows is, from 0 to P - 1."""
    total = torch.zeros(int(person.max()) + 1, emb.shape[1])
    return F.normalize(total.index_add_(0, torch.as_tensor(person), emb), dim=1)


def check_photos(photos: Dataset, people: np.ndarray, cfg: DictConfig) -> dict:
    """What InsightFace's public model shows about BFW's photos:
    "public": each photo's embedding (n, d);
    "doubtful": (n,), True if the BFW person whose mean embedding is nearest to the photo isn't
      its own;
    "nearest": {person: [cosine, split, label]}, the CASIA person whose mean embedding, from up
      to per_identity photos, is nearest to the person's, and the cosine between the two.
    """
    ev, cpu = cfg.eval, torch.device("cpu")
    model = OnnxModel(public_model.prepare(cfg.pipeline)).eval()
    names, person = np.unique(people, return_inverse=True)
    public = embed(model, photos, range(len(photos)), cpu, ev.batch_size)
    means = person_means(public, person)
    doubtful = (public @ means.T).argmax(1) != torch.as_tensor(person)
    nearest = {name: [-1.0, "", -1] for name in names.tolist()}
    for split in ("train", "val", "test"):
        casia = dataset(cfg, split)
        picked = pick_faces(casia.labels, ev.per_identity, ev.face_seed)
        emb = embed(model, casia, picked, cpu, ev.batch_size, ev.num_workers)
        cosines, labels = (means @ person_means(emb, casia.labels[picked]).T).max(1)
        for name, x, label in zip(nearest, cosines.tolist(), labels.tolist(), strict=True):
            nearest[name] = max(nearest[name], [x, split, label])
    return {"public": public, "doubtful": doubtful, "nearest": nearest}


def in_casia(checked: dict, same_person: float) -> dict[str, float]:
    """{person: cosine} for the BFW people who are also in CASIA, from check_photos' output."""
    return {name: x for name, (x, _, _) in checked["nearest"].items() if x >= same_person}


def photo_sets(people: np.ndarray, checked: dict, same_person: float) -> dict[str, np.ndarray]:
    """Which photos are in each of SETS (n,). Neither has the people who are also in CASIA."""
    kept = ~np.isin(people, list(in_casia(checked, same_person)))
    return {SETS[0]: kept & ~checked["doubtful"].numpy(), SETS[1]: kept}


@dataclass
class Group:
    """One group's photos, by their number in BFW, and whose each is, its people numbered from 0."""

    name: str
    photos: torch.Tensor
    person: torch.Tensor

    def counts(self) -> dict:
        n = torch.bincount(self.person)
        same = int((n * (n - 1) // 2).sum())
        return {
            "people": len(n),
            "photos": len(self.photos),
            "same-person pairs": same,
            "different-person pairs": len(self.photos) * (len(self.photos) - 1) // 2 - same,
        }


def split_groups(bfw: BFW, keep: np.ndarray) -> list[Group]:
    """The groups in GROUPS' order, with the photos keep (n,) marks."""
    groups = []
    for folder, name in GROUPS.items():
        photos = np.flatnonzero(keep & (bfw.groups == folder))
        person = np.unique(bfw.people[photos], return_inverse=True)[1]
        groups.append(Group(name, torch.as_tensor(photos), torch.as_tensor(person)))
    return groups


def scorer(fix: str, emb: torch.Tensor, saved: dict, results: dict, k: int) -> Score:
    """How evaluate.py scores a pair of emb's photos under fix, from a run's evaluation on val."""
    if fix == "as is":
        return cosine
    if fix == "unsure rule":
        direction = unsure_direction(saved["train ruined"].to(emb.device))
        return unsure_rule(emb @ direction, results["unsure cutoff"])
    return cohort_normalisation(*cohort_stats(emb, saved["cohort"].to(emb.device), k))


@dataclass
class Errors:
    """One group's errors at each of T thresholds, by person, so people can be resampled."""

    photos: torch.Tensor  # (P,): each person's photos
    rejected: torch.Tensor  # (T, P): same-person pairs rejected
    accepted: torch.Tensor  # (T, P, P): different-person pairs accepted, each counted once

    def rates(self, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(FAR, FNMR), each (R, T), with every person counted weights (R, P) times: a person's own
        pairs w times, and the pairs of people a and b w_a w_b times (verify.pair_histograms)."""
        n, w = self.photos.double(), weights.double()
        same = w @ (n * (n - 1) / 2)
        different = ((w @ n) ** 2 - w**2 @ n**2) / 2
        rejected = w @ self.rejected.double().T
        # Float32 holds these sums exactly: they are whole numbers under 2^24.
        accepted = torch.stack([((weights @ a).double() * w).sum(1) for a in self.accepted], 1)
        return accepted / different[:, None], rejected / same[:, None]


@torch.inference_mode()
def count_errors(
    emb: torch.Tensor, person: torch.Tensor, score: Score, thresholds: list[float], chunk=256
) -> Errors:
    """Every pair of emb's photos scored, and the errors at each threshold counted by person."""
    n, n_people = len(emb), int(person.max()) + 1
    columns = torch.arange(n, device=emb.device)
    rejected = torch.zeros(len(thresholds), n_people, device=emb.device)
    accepted = torch.zeros(len(thresholds), n_people, n_people, device=emb.device)
    one = torch.ones((), device=emb.device)
    for start in range(0, n, chunk):
        rows = columns[start : start + chunk]
        s = score(rows, emb[rows] @ emb.T)
        later = columns[None] > rows[:, None]
        same = person[rows, None] == person[None]
        for t, threshold in enumerate(thresholds):
            passed = s >= threshold
            r, _ = (later & same & ~passed).nonzero(as_tuple=True)
            rejected[t].index_put_((person[rows[r]],), one, accumulate=True)
            r, c = (later & ~same & passed).nonzero(as_tuple=True)
            accepted[t].index_put_((person[rows[r]], person[c]), one, accumulate=True)
    return Errors(torch.bincount(person, minlength=n_people), rejected, accepted)


def resamples(n_people: int, n_resamples: int, seed: int) -> torch.Tensor:
    """(n_resamples, n_people): how often each person is drawn in n_people draws with repeats."""
    generator = torch.Generator().manual_seed(seed)
    drawn = torch.randint(n_people, (n_resamples, n_people), generator=generator)
    return torch.zeros(n_resamples, n_people).scatter_add_(1, drawn, torch.ones(drawn.shape))


def run_rates(
    folder: Path,
    photos: Dataset,
    sets: dict[str, list[Group]],
    cfg: DictConfig,
    device: torch.device,
) -> tuple[dict, dict, torch.Tensor]:
    """One run's label, with the share of each group's photos its unsure rule flags; its rates,
    {(photo set, fix, FAR target, group): {measure: rates}}, on the group's people and then on each
    resample of them, with the false accepts counted; and its embedding of every photo."""
    ev = cfg.eval
    evaluation = folder / "eval-val"
    saved = torch.load(evaluation / "embeddings_val.pt", weights_only=True)
    results = json.loads((evaluation / "results_val.json").read_text())
    changed = [key for key in EMBEDDING_SETTINGS if saved["settings"][key] != ev[key]]
    if changed:
        raise SystemExit(f"{folder}: evaluated with other settings: {', '.join(changed)}")
    int8 = folder / "int8.onnx"
    ev.weights = str(int8 if int8.exists() else weights_in(folder))
    model = load_model(cfg).to(device).eval()
    everyone = embed(model, photos, range(len(photos)), device, ev.batch_size)
    direction = unsure_direction(saved["train ruined"].to(device))
    flagged = (everyone @ direction >= results["unsure cutoff"]).float().cpu()
    unsure = {group.name: float(flagged[group.photos].mean()) for group in sets[SETS[0]]}

    targets, rates = ev.bfw.far_targets, {}
    for which, groups in sets.items():
        for seed, group in enumerate(groups):
            emb, person = everyone[group.photos.to(device)], group.person.to(device)
            people = int(person.max()) + 1
            # The whole group first, then the same resamples for every run, fix and threshold.
            weights = torch.cat([torch.ones(1, people), resamples(people, ev.n_resamples, seed)])
            for fix in FIXES:
                thresholds = [results[f"{fix}: threshold at FAR {far:g}"] for far in targets]
                score = scorer(fix, emb, saved, results, ev.cohort_k)
                errors = count_errors(emb, person, score, thresholds)
                far, fnmr = (x.cpu().numpy() for x in errors.rates(weights.to(device)))
                accepts = errors.accepted.sum((1, 2)).tolist()
                for t, target in enumerate(targets):
                    rates[which, fix, target, group.name] = {
                        "FAR": far[:, t],
                        "FNMR": fnmr[:, t],
                        "false accepts": accepts[t],
                    }
    return {**saved["run"], "folder": str(folder), "unsure": unsure}, rates, everyone.cpu()


def against(group: np.ndarray, reference: np.ndarray, measure: str) -> dict:
    """group's rate against reference's: a ratio for FAR, a difference for FNMR. Each is (runs,
    1 + resamples), the first column being the whole group. It holds, "higher" or "lower", if the
    interval excludes no difference and every run is on that side."""

    def gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # A resample can have no false accepts, which makes the ratio inf, or nan if both have none.
        with np.errstate(divide="ignore", invalid="ignore"):
            return a / b if measure == "FAR" else a - b

    none = 1.0 if measure == "FAR" else 0.0
    means = gap(group.mean(0), reference.mean(0))
    low, high = np.quantile(means[1:], [0.025, 0.975])
    per_run = gap(group[:, 0], reference[:, 0])
    higher = low > none and (per_run > none).all()
    lower = high < none and (per_run < none).all()
    return {
        "value": float(means[0]),
        "per run": per_run.tolist(),
        "95% interval": [float(low), float(high)],
        "holds": "higher" if higher else "lower" if lower else None,  # None if the interval is nan
    }


def compare_groups(runs: list[dict], rates: list[dict], cfg: DictConfig) -> list[dict]:
    """One row for each combination, fix, FAR target, measure, group and photo set: the mean of the
    runs' rates, each run's, and the comparison with the reference group. There is no comparison of
    a FAR resting on fewer than MIN_ERRORS false accepts a run in either group. A difference
    counts, "higher" or "lower", if it holds that way in both photo sets."""
    b = cfg.eval.bfw
    reference = GROUPS[b.reference]
    by_folder = {run["folder"]: found for run, found in zip(runs, rates, strict=True)}
    rows = []
    for combination, members in compare.combinations(runs).items():
        found = [by_folder[run["folder"]] for run in members]
        settings = itertools.product(FIXES, b.far_targets, ("FAR", "FNMR"), GROUPS.values())
        for fix, far, measure, name in settings:
            versions = []
            for photos in SETS:
                ours, theirs = ([f[photos, fix, far, n] for f in found] for n in (name, reference))
                fewest = min(np.mean([r["false accepts"] for r in side]) for side in (ours, theirs))
                compared = name != reference and (measure == "FNMR" or fewest >= MIN_ERRORS)
                values, base = (np.stack([r[measure] for r in side]) for side in (ours, theirs))
                versions.append(
                    {
                        "combination": compare.name(combination),
                        "fix": fix,
                        "FAR target": far,
                        "measure": measure,
                        "group": name,
                        "photos": photos,
                        "mean": float(values[:, 0].mean()),
                        "per run": values[:, 0].tolist(),
                        "false accepts": [r["false accepts"] for r in ours],
                        "against reference": against(values, base, measure) if compared else None,
                    }
                )
            gaps = [version["against reference"] for version in versions]
            holds = {gap["holds"] if gap else None for gap in gaps}
            counts = holds.pop() if len(holds) == 1 else None
            rows += [{**version, "counts": counts} for version in versions]
    return rows


def show(row: dict) -> str:
    """A rate, then its comparison with the reference group, marked if it counts: a FAR's as a
    ratio, an FNMR's in percentage points."""
    is_far, versus = row["measure"] == "FAR", row["against reference"]
    rate = f"{row['mean']:.1e}" if is_far else f"{row['mean']:.1%}"
    if versus is None:
        return rate

    def form(x: float) -> str:
        if is_far:
            return f"{x:.2f}" if x < 10 else f"{x:.0f}"
        return f"{round(100 * x, 1) + 0.0:+.1f}"  # + 0.0 so that none shows as -0.0

    low, high = versus["95% interval"]
    interval = f"[{form(low)}, {form(high)}]"
    return f"{rate}, {MARKS[row['counts']]}{form(versus['value'])}{'×' * is_far} {interval}"


def report(summary: dict) -> str:
    """The Markdown tables, on the first photo set."""
    names, reference = list(summary["groups"]), summary["reference"]
    in_casia, doubtful = summary["people in CASIA"], summary["doubtful photos"]
    lines = ["# Error rates by group on BFW", ""]
    lines += ["| Group | People | Photos | Same-person pairs | Different-person pairs | Doubtful |"]
    lines += ["|---" * 6 + "|"]
    for name, counts in summary["groups"].items():
        cells = " | ".join(f"{n:,}" for n in counts.values())
        lines.append(f"| {name} | {cells} | {doubtful[name]} |")
    lines += [
        "",
        f"**Left out:** the doubtful photos, and {len(in_casia)} people who are also in "
        "CASIA-WebFace. InsightFace's public model finds both. A doubtful photo is closer to "
        "another BFW person's mean embedding than to its own person's. The people left out have "
        f"mean embeddings with a cosine of {min(in_casia.values()):.2f} or more with a CASIA "
        f"person's. Everyone else's is {summary['highest cosine of the others']:.2f} or less.",
        "",
        f"Each rate is the mean of a model's runs. After it is its comparison with {reference}, "
        "with a 95% interval over people. ▲ marks a rate that counts as higher, and ▼ one that "
        "counts as lower: the interval excludes no difference and every run agrees on the "
        "direction, both without the doubtful photos and with them.",
    ]
    rows = {
        (r["measure"], r["FAR target"], r["combination"], r["group"], r["fix"]): r
        for r in summary["rows"]
        if r["photos"] == SETS[0]
    }
    models = list(dict.fromkeys(r["combination"] for r in summary["rows"]))
    targets = list(dict.fromkeys(r["FAR target"] for r in summary["rows"]))
    about = {
        "FAR": f"The share of different-person pairs accepted, and its ratio to {reference}'s. "
        f"There is no ratio if either group averages fewer than {MIN_ERRORS} accepted pairs a run.",
        "FNMR": "The share of same-person pairs rejected, and how many percentage points it is "
        f"above {reference}'s.",
    }
    for measure, meaning in about.items():
        for far in targets:
            lines += ["", f"## {measure}, at the threshold for FAR {far:g} on val", "", meaning, ""]
            lines += ["| Model | Group | " + " | ".join(SCORINGS.values()) + " |"]
            lines += ["|---" * (2 + len(FIXES)) + "|"]
            for model in models:
                for name in names:
                    cells = " | ".join(show(rows[measure, far, model, name, fix]) for fix in FIXES)
                    lines.append(f"| {model} | {name} | {cells} |")
    lines += ["", "## Photos the unsure rule flags", "", "It flags 1% of val's photos.", ""]
    lines += ["| Run | " + " | ".join(names) + " |", "|---" * (1 + len(names)) + "|"]
    for run in summary["runs"]:
        cells = " | ".join(f"{run['unsure'][name]:.2%}" for name in names)
        title = f"{compare.name((run['model'], run['head']))}, seed {run['seed']}"
        lines.append(f"| {title} | {cells} |")
    return "\n".join(lines)


def run(cfg: DictConfig) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev, b = cfg.eval, cfg.eval.bfw
    bfw = BFW(download(cfg))
    loader = DataLoader(bfw, batch_size=ev.batch_size, num_workers=ev.num_workers)
    photos = TensorDataset(torch.cat([faces for faces, _ in loader]), torch.zeros(len(bfw)))
    checked = check_photos(photos, bfw.people, cfg)
    shared, masks = in_casia(checked, b.same_person), photo_sets(bfw.people, checked, b.same_person)
    sets = {name: split_groups(bfw, keep) for name, keep in masks.items()}

    runs, rates, embeddings = [], [], []
    for folder in map(Path, cfg.compare.runs):
        found, by_group, emb = run_rates(folder, photos, sets, cfg, device)
        runs.append(found)
        rates.append(by_group)
        embeddings.append(emb)
        print("scored", folder)
    summary = {
        "reference": GROUPS[b.reference],
        "groups": {group.name: group.counts() for group in sets[SETS[0]]},
        "people in CASIA": shared,
        "highest cosine of the others": max(
            x for name, (x, _, _) in checked["nearest"].items() if name not in shared
        ),
        "doubtful photos": {
            every.name: len(every.photos) - len(group.photos)
            for group, every in zip(*sets.values(), strict=True)
        },
        "runs": runs,
        "rows": compare_groups(runs, rates, cfg),
    }
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    everything = {"people": bfw.people.tolist(), **checked, "runs": runs, "embeddings": embeddings}
    torch.save(everything, out / SAVED)
    text = report(summary)
    (out / "bfw.md").write_text(text + "\n")
    (out / "bfw.json").write_text(json.dumps(summary, indent=1))
    print(text)
    return summary


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
