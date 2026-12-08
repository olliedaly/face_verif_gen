"""Find M7's weakness: the slice of val same-person pairs whose FNMR rises most above the FNMR of
all of them, for the runs in cfg.gap.runs scored with cohort normalisation. The rule is in
predictions.md, "Predictions for M7".

For each run (seed): each same-person pair is rejected if its cohort-normalised score is below
the threshold evaluate.py sets on val at FAR cfg.gap.far, and flagged if either photo is among
the cfg.eval.unsure_share of val photos closest to the run's unsure direction. Pairs are sliced
four ways by their photos' tags (tags.py). A slice's rise is its FNMR minus the FNMR of all pairs.

The weakness is the slice with the largest rise averaged over the runs, if it has at least
min_pairs pairs from min_people people, its rise is positive for every run, and removing pairs
with a flagged photo leaves more than (1 - max_unsure_drop) of its rise. Each slice's 95%
interval comes from resampling val's people, with each run's threshold held fixed.

Writes <out_dir>/slices_val.md, slices_val.json, and weakness_failures_val.csv: the weakness's
pairs that every run rejects, by path, for looking at privately.

  uv run python -m face_verif_gen.slices out_dir=outputs/m7
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from face_verif_gen import metrics
from face_verif_gen.evaluate import EMBEDDING_SETTINGS
from face_verif_gen.fixes import (
    COHORT_RANGE,
    cohort_normalisation,
    cohort_stats,
    unsure_cutoff,
    unsure_direction,
)
from face_verif_gen.verify import bin_edges, pair_histograms

FIX = "cohort normalisation"


def same_person_pairs(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(i, j), i < j: every pair of photos with the same label, person by person."""
    rows, columns = [], []
    for label in np.unique(labels):
        photos = np.flatnonzero(labels == label)
        a, b = np.triu_indices(len(photos), 1)
        rows.append(photos[a])
        columns.append(photos[b])
    return np.concatenate(rows), np.concatenate(columns)


def pair_scores(emb, mean, sd, i, j) -> torch.Tensor:
    """Cohort-normalised scores of pairs (i, j), as cohort_normalisation scores them."""
    cos = (emb[i] * emb[j]).sum(1)
    return ((cos - mean[i]) / sd[i] + (cos - mean[j]) / sd[j]) / 2


def threshold_at_far(emb, labels, mean, sd, far: float) -> float:
    """The cohort-normalised threshold at FAR far over all different-person pairs, set as
    evaluate.py sets it."""
    genuine, impostor = pair_histograms(
        emb, labels, cohort_normalisation(mean, sd), None, *COHORT_RANGE
    )
    edges = bin_edges(*COHORT_RANGE)
    return metrics.tar_at_far(edges, edges, far, genuine, impostor)[1]


def judge_run(saved: dict, cfg: DictConfig, device: torch.device, split: str = "val") -> dict:
    """One run's verdict on every same-person pair of split: rejected and flagged, (P,) bools.
    The threshold and the unsure cut-off are set on val, as evaluate.py sets them."""
    changed = [key for key in EMBEDDING_SETTINGS if saved["settings"][key] != cfg.eval[key]]
    if changed:
        raise SystemExit(f"embeddings made with other settings: {', '.join(changed)}")
    cohort = saved["cohort"].to(device)
    direction = unsure_direction(saved["train ruined"].to(device))
    val = saved["val"]
    emb, labels = val["emb"].to(device), val["labels"].to(device)
    mean, sd = cohort_stats(emb, cohort, cfg.eval.cohort_k)
    threshold = threshold_at_far(emb, labels, mean, sd, cfg.gap.far)
    cutoff = unsure_cutoff(emb @ direction, cfg.eval.unsure_share)
    scored = saved[split]
    if split != "val":
        emb, labels = scored["emb"].to(device), scored["labels"].to(device)
        mean, sd = cohort_stats(emb, cohort, cfg.eval.cohort_k)
    i, j = (torch.as_tensor(x, device=device) for x in same_person_pairs(labels.cpu().numpy()))
    unsure = emb @ direction >= cutoff
    return {
        "paths": list(scored["paths"]),
        "labels": labels.cpu().numpy(),
        "rejected": (pair_scores(emb, mean, sd, i, j) < threshold).cpu().numpy(),
        "flagged": (unsure[i] | unsure[j]).cpu().numpy(),
        "threshold": threshold,
    }


def slice_pairs(tags: pd.DataFrame, i: np.ndarray, j: np.ndarray, g: DictConfig) -> pd.DataFrame:
    """Each pair's slice in each grouping, as a name; each column's categories are its slices
    in order. tags: one row per photo, in i and j's numbering. Percentage cut-offs are over these
    photos."""
    yaw = tags["yaw"].abs().to_numpy()  # left and right alike: the model was trained mirrored
    sharp = tags["sharpness"].to_numpy()
    bright = tags["brightness"].to_numpy()
    groupings = {
        "turn difference": (np.abs(yaw[i] - yaw[j]), list(g.turn_cuts), "{:g}°"),
        "blurrier photo's sharpness": (
            np.minimum(sharp[i], sharp[j]),
            list(np.percentile(sharp, list(g.sharpness_shares))),
            "{:.1f}",
        ),
        "darker photo's brightness": (
            np.minimum(bright[i], bright[j]),
            list(np.percentile(bright, list(g.dark_shares))),
            "{:.1f}",
        ),
        "brighter photo's brightness": (
            np.maximum(bright[i], bright[j]),
            list(np.percentile(bright, list(g.bright_shares))),
            "{:.1f}",
        ),
    }
    sliced = {}
    for name, (value, cuts, form) in groupings.items():
        ends = [form.format(c) for c in cuts]
        names = [f"under {ends[0]}"]
        names += [f"{a} to {b}" for a, b in zip(ends[:-1], ends[1:], strict=True)]
        names += [f"{ends[-1]} and over"]
        names = [f"{name}: {n}" for n in names]
        sliced[name] = pd.Categorical.from_codes(np.digitize(value, cuts), names)
    return pd.DataFrame(sliced)


def per_person(mask: np.ndarray, people: np.ndarray, n_people: int, values=None) -> np.ndarray:
    """(n_people,) count of masked pairs per person, or the sum of values over them."""
    weights = None if values is None else values[mask].astype(np.float64)
    return np.bincount(people[mask], weights, minlength=n_people)


def slice_table(
    sliced: pd.DataFrame,
    people: np.ndarray,
    rejected: np.ndarray,
    flagged: np.ndarray,
    n_resamples: int,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per slice: pairs, people, FNMR and rise per run, mean rise, its 95% interval over
    resampled people, and the mean rise without flagged pairs. rejected and flagged: (runs, P)."""
    n_people = int(people.max()) + 1
    draws = torch.randint(
        n_people, (n_resamples, n_people), generator=torch.Generator().manual_seed(seed)
    )
    weights = torch.stack([torch.bincount(d, minlength=n_people) for d in draws]).double().numpy()
    everyone = np.ones(len(people), bool)
    runs = range(len(rejected))

    def fnmr(mask, keep=None):
        """(runs,) FNMR over masked pairs, and (runs, resamples) over resampled people."""
        point, resampled = [], []
        for r in runs:
            m = mask if keep is None else mask & keep[r]
            pairs = per_person(m, people, n_people)
            wrong = per_person(m, people, n_people, rejected[r])
            point.append(wrong.sum() / pairs.sum())
            resampled.append((weights @ wrong) / (weights @ pairs))
        return np.array(point), np.array(resampled)

    overall, overall_resampled = fnmr(everyone)
    readable = ~flagged
    overall_readable, _ = fnmr(everyone, readable)
    rows = []
    for column in sliced.columns:
        for name in sliced[column].cat.categories:
            mask = (sliced[column] == name).to_numpy()
            point, resampled = fnmr(mask)
            rise = point - overall
            low, high = np.quantile((resampled - overall_resampled).mean(0), [0.025, 0.975])
            without, _ = fnmr(mask, readable)
            rows.append(
                {
                    "grouping": column,
                    "slice": name,
                    "pairs": int(mask.sum()),
                    "people": len(np.unique(people[mask])),
                    "FNMR per run": point.tolist(),
                    "rise per run": rise.tolist(),
                    "mean rise": float(rise.mean()),
                    "95% interval": [float(low), float(high)],
                    "mean rise without flagged pairs": float((without - overall_readable).mean()),
                }
            )
    table = pd.DataFrame(rows)
    table.attrs["overall FNMR per run"] = overall.tolist()
    return table


def choose(table: pd.DataFrame, min_pairs: int, min_people: int, max_unsure_drop: float):
    """The rule: the row index of the weakness, or None. Also each row's reason if passed over."""
    reasons = {}
    for index in table.sort_values("mean rise", ascending=False).index:
        row = table.loc[index]
        if row["pairs"] < min_pairs or row["people"] < min_people:
            reasons[index] = "too small"
        elif min(row["rise per run"]) <= 0:
            reasons[index] = "rise not positive for every run"
        elif row["mean rise without flagged pairs"] < (1 - max_unsure_drop) * row["mean rise"]:
            reasons[index] = "mostly unreadable photos"
        else:
            return index, reasons
    return None, reasons


def report(table: pd.DataFrame, chosen, reasons: dict) -> str:
    overall = table.attrs["overall FNMR per run"]
    lines = [
        "# The weakness on val",
        "",
        "FNMR of all same-person pairs per run: " + ", ".join(f"{x:.1%}" for x in overall),
        "",
        "| Slice | Pairs | People | FNMR per run | Mean rise (points) | 95% interval | "
        "Without flagged |",
        "|---|---|---|---|---|---|---|",
    ]
    for index, row in table.iterrows():
        mark = "**" if index == chosen else ""
        low, high = row["95% interval"]
        lines.append(
            f"| {mark}{row['slice']}{mark} | {row['pairs']:,} | {row['people']} | "
            + ", ".join(f"{x:.1%}" for x in row["FNMR per run"])
            + f" | {100 * row['mean rise']:+.1f} | {100 * low:+.1f} to {100 * high:+.1f} | "
            f"{100 * row['mean rise without flagged pairs']:+.1f} |"
        )
    lines.append("")
    if chosen is None:
        lines.append("No slice passes the rule.")
    else:
        lines.append(f"The weakness: **{table.loc[chosen, 'slice']}**.")
        for index, reason in reasons.items():
            lines.append(f"- Passed over: {table.loc[index, 'slice']} ({reason}).")
    return "\n".join(lines)


def run(cfg: DictConfig) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = cfg.gap
    judged = []
    for folder in g.runs:
        saved = torch.load(Path(folder) / "eval-val" / "embeddings_val.pt", weights_only=True)
        judged.append(judge_run(saved, cfg, device))
        results = json.loads((Path(folder) / "eval-val" / "results_val.json").read_text())
        expected = 1 - results[f"{FIX}: TAR at FAR {g.far:g}"]
        found = judged[-1]["rejected"].mean()
        if abs(found - expected) > 1e-4:  # the same threshold as evaluate.py, or stop
            raise SystemExit(f"{folder}: FNMR {found:.4%}, evaluate.py gives {expected:.4%}")
    paths = judged[0]["paths"]
    if any(j["paths"] != paths for j in judged):
        raise SystemExit("the runs scored different photos")
    tags = pd.read_parquet(g.tags).set_index("path").loc[paths].reset_index()
    if not (tags["label"].to_numpy() == judged[0]["labels"]).all():
        raise SystemExit(f"{g.tags} labels these photos differently from the embeddings")
    i, j = same_person_pairs(tags["label"].to_numpy())
    rejected = np.stack([r["rejected"] for r in judged])
    flagged = np.stack([r["flagged"] for r in judged])
    sliced = slice_pairs(tags, i, j, g)
    people = tags["label"].to_numpy()[i]
    table = slice_table(sliced, people, rejected, flagged, cfg.eval.n_resamples)
    chosen, reasons = choose(table, g.min_pairs, g.min_people, g.max_unsure_drop)

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = report(table, chosen, reasons)
    (out / "slices_val.md").write_text(text + "\n")
    summary = {
        "runs": list(g.runs),
        "thresholds": [r["threshold"] for r in judged],
        "overall FNMR per run": table.attrs["overall FNMR per run"],
        "weakness": None if chosen is None else table.loc[chosen, "slice"],
        "slices": table.to_dict("records"),
    }
    (out / "slices_val.json").write_text(json.dumps(summary, indent=1))
    if chosen is not None:
        column, name = table.loc[chosen, ["grouping", "slice"]]
        failing = (sliced[column] == name).to_numpy() & rejected.all(0)
        pd.DataFrame(
            {
                "photo 1": tags["path"].to_numpy()[i[failing]],
                "photo 2": tags["path"].to_numpy()[j[failing]],
            }
        ).to_csv(out / "weakness_failures_val.csv", index=False)
    print(text)
    return table


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
