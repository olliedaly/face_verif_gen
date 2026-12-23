"""Error rates by demographic group on BFW, with the same FAR in every group.

bfw.py uses one threshold for everyone, so a group can differ from another in both its errors. Here
each group has a threshold of its own, the lowest that keeps its FAR at or under a target. That
leaves one error to compare: FNMR, the share of its same-person pairs rejected. It's measured at
each target in cfg.eval.bfw.same_fars, for every run bfw.py scored, as trained and with cohort
normalisation. In each resample of people the thresholds are set again.

To see whether the groups' photos explain a difference, it's measured on three more photo sets, each
a part of the photos that aren't doubtful:
  sharper half: by how little blurring a face again changes it (blurriness);
  not enlarged: the face spans at least 112 pixels in the original photo;
  identified: InsightFace's public model accepts the photo with at least half of its person's
  others, at its own threshold for the strictest target, set on val.

These comparisons were added after bfw.py's results were seen. A difference counts by the rule
written before them (predictions.md, "BFW"): its interval excludes no difference and every run
agrees on its direction, both without the doubtful photos and with them.

Reads the embeddings bfw.py saved in out_dir, and writes same_far.md and same_far.json there.

  uv run python -m face_verif_gen.bfw_same_far out_dir=outputs/bfw
"""

import itertools
import json
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from face_verif_gen import compare
from face_verif_gen.bfw import (
    BFW,
    GROUPS,
    SAVED,
    SCORINGS,
    SETS,
    Group,
    against,
    download,
    photo_sets,
    resamples,
    scorer,
    show,
    split_groups,
)
from face_verif_gen.pipeline import TEMPLATE, similarity
from face_verif_gen.verify import Score

FIXES = ("as is", "cohort normalisation")
SUBSETS = ("sharper half", "not enlarged", "identified")
LUMA = (0.299, 0.587, 0.114)  # how much red, green and blue add to brightness


def blurriness(photos: torch.Tensor, strip: int = 9) -> torch.Tensor:
    """How blurred each uint8 photo (n, 3, 112, 112) is, from 0 to 1 (Crete et al., SPIE 2007).

    Blurring a sharp photo removes much of the difference between neighbouring pixels, and blurring
    a blurred one removes little. This is the share left after averaging over strips of strip
    pixels, down or across, whichever leaves more. Only the middle 80 x 80 pixels are used, to
    leave out the black corners aligning can add.
    """
    weights = torch.tensor(LUMA, device=photos.device)[:, None, None]
    grey = (photos[:, :, 16:96, 16:96].float() * weights).sum(1, keepdim=True)
    left = []
    for axis, size in ((2, (strip, 1)), (3, (1, strip))):
        pad = (size[0] // 2, size[1] // 2)
        again = F.avg_pool2d(grey, size, stride=1, padding=pad, count_include_pad=False)
        before, after = (x.diff(dim=axis).abs() for x in (grey, again))
        removed = (before - after).clamp(min=0).sum((1, 2, 3))
        left.append(1 - removed / before.sum((1, 2, 3)).clamp(min=1e-6))
    return torch.stack(left).amax(0)


def enlarged(points: np.ndarray) -> np.ndarray:
    """(n,): whether aligning each face made it larger, from its landmarks in the original photo
    (n, 5, 2)."""
    return np.array([np.hypot(*similarity(p, TEMPLATE)[:, 0]) > 1 for p in points])


def identified(emb: torch.Tensor, person: torch.Tensor, threshold: float) -> torch.Tensor:
    """(n,): whether each photo's cosine reaches threshold with at least half of its person's other
    photos. A person's only photo isn't identified."""
    found = torch.zeros(len(emb), dtype=torch.bool)
    for p in range(int(person.max()) + 1):
        rows = (person == p).nonzero().squeeze(1)
        accepted = (emb[rows] @ emb[rows].T >= threshold).fill_diagonal_(False).sum(1)
        found[rows] = accepted >= max(len(rows) - 1, 1) / 2
    return found


def every_set(faces: BFW, saved: dict, cfg: DictConfig, device: torch.device) -> dict:
    """{name: (n,)}: which photos are in each of SETS and SUBSETS."""
    ev = cfg.eval
    sets = photo_sets(faces.people, saved, ev.bfw.same_person)
    clear = sets[SETS[0]]
    loader = DataLoader(faces, batch_size=ev.batch_size, num_workers=ev.num_workers)
    blur = torch.cat([blurriness(photos.to(device)).cpu() for photos, _ in loader]).numpy()
    thresholds = json.loads(Path(ev.bfw.public_results).read_text())
    threshold = thresholds[f"as is: threshold at FAR {min(ev.bfw.same_fars):g}"]
    person = torch.as_tensor(np.unique(faces.people[clear], return_inverse=True)[1])
    known = np.zeros(len(clear), dtype=bool)
    known[clear] = identified(saved["public"][torch.as_tensor(clear)], person, threshold).numpy()
    subsets = (clear & (blur <= np.median(blur[clear])), clear & ~enlarged(faces.points), known)
    return sets | dict(zip(SUBSETS, subsets, strict=True))


@torch.inference_mode()
def fnmr_at_own_thresholds(
    emb: torch.Tensor,
    person: torch.Tensor,
    score: Score,
    weights: torch.Tensor,
    fars: list[float],
    batch: int = 50,
) -> torch.Tensor:
    """(R, F): one group's FNMR at the lowest threshold that keeps its FAR at or under each of fars,
    with every person counted weights (R, P) times, as in bfw.Errors.rates."""
    n = len(emb)
    i, j = torch.triu_indices(n, n, 1, device=emb.device)
    scores = score(torch.arange(n, device=emb.device), emb @ emb.T)[i, j]
    same = person[i] == person[j]
    genuine, order = scores[same].sort()
    owner = person[i[same]][order]
    # The thresholds lie among the highest-scoring different-person pairs, so only about twice as
    # many as the loosest FAR accepts are kept.
    different = (~same).nonzero().squeeze(1)
    kept = min(len(different), 1000 + int(2 * max(fars) * len(different)))
    highest, order = scores[different].topk(kept)
    a, b = person[i[different[order]]], person[j[different[order]]]
    highest = F.pad(highest, (0, 1), value=-torch.inf)  # for when no pair has to be rejected

    photos, rates = torch.bincount(person).double(), []
    for w in weights.double().split(batch):
        pairs = ((w @ photos) ** 2 - w**2 @ photos**2) / 2
        accepted = (w[:, a] * w[:, b]).cumsum(1)  # different-person pairs, from the highest score
        rejected = F.pad(w[:, owner].cumsum(1), (1, 0))  # same-person pairs, from the lowest score
        found = []
        for far in fars:
            # The highest-scoring pair that has to be rejected. The threshold is just above its
            # score, so same-person pairs that score the same or less are rejected too.
            first = torch.searchsorted(accepted, far * pairs[:, None], right=True)
            if kept < len(different) and int(first.max()) == kept:
                raise RuntimeError(f"FAR {far:g} accepts more than the {kept:,} pairs kept")
            under = torch.searchsorted(genuine, highest[first], right=True)
            found.append(rejected.gather(1, under).squeeze(1) / rejected[:, -1])
        rates.append(torch.stack(found, 1))
    return torch.cat(rates)


def run_rates(
    folder: Path,
    everyone: torch.Tensor,
    sets: dict[str, list[Group]],
    cfg: DictConfig,
    device: torch.device,
) -> dict:
    """One run's FNMRs, {(photo set, fix, group): (1 + resamples, FARs)}: on the group's people,
    then on each resample of them, the same ones as bfw.py's. everyone: the run's embedding of
    every photo."""
    ev, everyone = cfg.eval, everyone.to(device)
    saved = torch.load(folder / "eval-val" / "embeddings_val.pt", weights_only=True)
    rates = {}
    for which, groups in sets.items():
        for seed, group in enumerate(groups):
            emb, person = everyone[group.photos.to(device)], group.person.to(device)
            people = int(person.max()) + 1
            weights = torch.cat([torch.ones(1, people), resamples(people, ev.n_resamples, seed)])
            for fix in FIXES:
                score = scorer(fix, emb, saved, {}, ev.cohort_k)
                found = fnmr_at_own_thresholds(
                    emb, person, score, weights.to(device), list(ev.bfw.same_fars)
                )
                rates[which, fix, group.name] = found.cpu().numpy()
    return rates


def compare_groups(runs: list[dict], rates: list[dict], cfg: DictConfig) -> list[dict]:
    """One row for each combination, fix, FAR, group and photo set: the mean of the runs' FNMRs,
    each run's, and the comparison with the reference group's. In SETS a difference counts,
    "higher" or "lower", if it holds that way in both. In SUBSETS, "counts" is how it holds there.
    """
    b = cfg.eval.bfw
    reference, rows = GROUPS[b.reference], []
    by_folder = {run["folder"]: found for run, found in zip(runs, rates, strict=True)}
    for combination, members in compare.combinations(runs).items():
        found = [by_folder[run["folder"]] for run in members]
        settings = itertools.product(FIXES, enumerate(b.same_fars), GROUPS.values())
        for fix, (f, far), name in settings:
            versions = {}
            for photos in (*SETS, *SUBSETS):
                ours, theirs = (
                    np.stack([r[photos, fix, group][:, f] for r in found])
                    for group in (name, reference)
                )
                gap = against(ours, theirs, "FNMR") if name != reference else None
                versions[photos] = {
                    "combination": compare.name(combination),
                    "fix": fix,
                    "FAR": far,
                    "measure": "FNMR",
                    "group": name,
                    "photos": photos,
                    "mean": float(ours[:, 0].mean()),
                    "per run": ours[:, 0].tolist(),
                    "against reference": gap,
                    "counts": gap["holds"] if gap else None,
                }
            holds = {versions[photos]["counts"] for photos in SETS}
            both = holds.pop() if len(holds) == 1 else None
            for photos in SETS:
                versions[photos]["counts"] = both
            rows += versions.values()
    return rows


def report(summary: dict) -> str:
    """The Markdown tables."""
    rows, reference = summary["rows"], summary["reference"]
    found = {(r["FAR"], r["combination"], r["group"], r["fix"], r["photos"]): r for r in rows}
    models = list(dict.fromkeys(r["combination"] for r in rows))
    fars = sorted({r["FAR"] for r in rows})
    lines = [
        "# FNMR by group on BFW, with the same FAR in every group",
        "",
        "The share of same-person pairs rejected, with a threshold for each group that keeps its "
        "FAR at or under the one named, on the photos that aren't doubtful. Each is the mean of a "
        f"model's runs. After it is how many percentage points it is above {reference}'s, with a "
        "95% interval over people. ▲ marks one that counts as higher, and ▼ one that counts as "
        "lower: the interval excludes no difference and every run agrees on the direction, both "
        "without the doubtful photos and with them.",
    ]
    for far in fars:
        lines += ["", f"## FAR {far:g}", ""]
        lines += ["| Model | Group | " + " | ".join(SCORINGS[fix] for fix in FIXES) + " |"]
        lines += ["|---" * (2 + len(FIXES)) + "|"]
        for model, name in itertools.product(models, GROUPS.values()):
            cells = " | ".join(show(found[far, model, name, fix, SETS[0]]) for fix in FIXES)
            lines.append(f"| {model} | {name} | {cells} |")
    lines += [
        "",
        "## By photo set",
        "",
        f"In how many of the {len(models) * len(FIXES)} cases, {len(models)} models as trained and "
        f"with cohort normalisation, a group's FNMR is higher than {reference}'s at each FAR. In "
        "the first two photo sets it has to count. In the other three it has to hold there: the "
        "interval excludes no difference and every run agrees.",
        "",
        "| Photos | Group | Number of photos | "
        + " | ".join(f"FAR {far:g}" for far in fars)
        + " |",
        "|---" * (3 + len(fars)) + "|",
    ]
    for photos, name in itertools.product((*SETS, *SUBSETS), GROUPS.values()):
        cells = []
        for far in fars:
            cases = (found[far, m, name, fix, photos] for m in models for fix in FIXES)
            cells.append(str(sum(case["counts"] == "higher" for case in cases)))
        cells = [""] * len(fars) if name == reference else cells
        number = f"{summary['photos'][photos][name]:,}"
        lines.append(f"| {photos} | {name} | {number} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(cfg: DictConfig) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    saved = torch.load(out / SAVED, weights_only=True)
    faces = BFW(download(cfg))
    if faces.people.tolist() != saved["people"]:
        raise SystemExit(f"{out / SAVED} holds other photos' embeddings: run bfw.py again")
    masks = every_set(faces, saved, cfg, device)
    sets = {name: split_groups(faces, keep) for name, keep in masks.items()}

    rates = []
    for found, emb in zip(saved["runs"], saved["embeddings"], strict=True):
        rates.append(run_rates(Path(found["folder"]), emb, sets, cfg, device))
        print("scored", found["folder"])
    summary = {
        "reference": GROUPS[cfg.eval.bfw.reference],
        "photos": {
            name: {group.name: len(group.photos) for group in groups}
            for name, groups in sets.items()
        },
        "rows": compare_groups(saved["runs"], rates, cfg),
    }
    text = report(summary)
    (out / "same_far.md").write_text(text + "\n")
    (out / "same_far.json").write_text(json.dumps(summary, indent=1))
    print(text)
    return summary


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
