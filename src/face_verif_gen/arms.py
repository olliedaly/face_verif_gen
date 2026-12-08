"""M7's result: each arm's runs against the baseline runs, over all same-person pairs and over
each turn-difference slice, on gap.split's people. A run's FNMR is the share of same-person pairs
it rejects at its own val threshold (cohort normalisation, FAR gap.far). An arm's change is the
mean FNMR of its runs minus the mean of the baseline runs, with a 95% interval over resampled
people, the same resamples for every arm.

Baseline: gap.runs. Arms: gap.arms. Each run needs eval-<split>/embeddings_<split>.pt, and the
split's photos need tags (tags.py). Writes <out_dir>/arms_<split>.md and arms_<split>.json.

  uv run python -m face_verif_gen.arms out_dir=outputs/m7/arms   # val
  uv run python -m face_verif_gen.arms eval.split=test gap.split=test out_dir=outputs/m7/arms
                                                                  # test, once
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from face_verif_gen.slices import FIX, judge_run, same_person_pairs, slice_pairs
from face_verif_gen.verify import subject_bootstrap

BASELINE = "baseline"
EVERY_PAIR = "all same-person pairs"


def judge_group(runs: list, cfg: DictConfig, device: torch.device) -> list[dict]:
    """judge_run for each run on gap.split, checked against evaluate.py's FNMR for that run."""
    split = cfg.gap.split
    judged = []
    for run in runs:
        folder = Path(run) / f"eval-{split}"
        saved = torch.load(folder / f"embeddings_{split}.pt", weights_only=True)
        judged.append(judge_run(saved, cfg, device, split))
        results = json.loads((folder / f"results_{split}.json").read_text())
        expected = 1 - results[f"{FIX}: TAR at FAR {cfg.gap.far:g}, val threshold"]
        found = judged[-1]["rejected"].mean()
        if abs(found - expected) > 1e-4:  # the same threshold as evaluate.py, or stop
            raise SystemExit(f"{run}: FNMR {found:.4%}, evaluate.py gives {expected:.4%}")
    return judged


def change_table(
    sets: dict[str, np.ndarray],
    people: np.ndarray,
    rejected: dict[str, np.ndarray],
    n_resamples: int,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per pair set and group: pairs, people, FNMR per run, mean FNMR, and for an arm its
    change from the baseline with a 95% interval over resampled people.

    sets: name -> (P,) bool, the pairs in it. people: (P,) each pair's person, 0 to n - 1.
    rejected: group -> (runs, P) bool; the first group is the baseline."""
    n_people = int(people.max()) + 1
    groups = list(rejected)
    masks = list(sets.values())

    def count(mask: np.ndarray) -> np.ndarray:
        return np.bincount(people[mask], minlength=n_people).astype(np.float64)

    pairs = np.stack([count(m) for m in masks])  # (S, n_people): each set's pairs per person
    # per group, (S, runs, n_people): each run's rejected pairs per person in each set
    wrong = [np.stack([[count(m & r) for r in rejected[g]] for m in masks]) for g in groups]

    def mean_fnmr(weights: np.ndarray) -> np.ndarray:
        """(S, groups): each group's FNMR averaged over its runs, people weighted."""
        return np.stack([((w @ weights) / (pairs @ weights)[:, None]).mean(1) for w in wrong], 1)

    point = mean_fnmr(np.ones(n_people))
    change = point[:, 1:] - point[:, :1]

    def statistic(weights: torch.Tensor) -> np.ndarray:
        fnmr = mean_fnmr(weights.double().numpy())
        return fnmr[:, 1:] - fnmr[:, :1]

    low, high = subject_bootstrap(statistic, n_people, n_resamples, seed)
    rows = []
    for s, name in enumerate(sets):
        for g, group in enumerate(groups):
            per_run = (wrong[g][s].sum(1) / pairs[s].sum()).tolist()
            row = {
                "pairs": name,
                "group": group,
                "pair count": int(masks[s].sum()),
                "people": int((pairs[s] > 0).sum()),
                "FNMR per run": per_run,
                "mean FNMR": float(point[s, g]),
                "change": None,
                "95% interval": None,
            }
            if g > 0:
                row["change"] = float(change[s, g - 1])
                row["95% interval"] = [float(low[s, g - 1]), float(high[s, g - 1])]
            rows.append(row)
    return pd.DataFrame(rows)


def report(table: pd.DataFrame, split: str, far: float) -> str:
    groups = list(dict.fromkeys(table["group"]))
    lines = [
        f"# M7's arms on {split}",
        "",
        f"FNMR: the share of same-person pairs a run rejects at its own val threshold "
        f"(cohort normalisation, FAR {far:g}). Mean of the runs, then each run.",
        "",
        "| Pairs | Pairs (people) | " + " | ".join(groups) + " |",
        "|---|---|" + "---|" * len(groups),
    ]
    by_set = table.groupby("pairs", sort=False)
    for name, rows in by_set:
        first = rows.iloc[0]
        cells = [
            f"{r['mean FNMR']:.1%} ({', '.join(f'{x:.1%}' for x in r['FNMR per run'])})"
            for _, r in rows.iterrows()
        ]
        lines.append(
            f"| {name} | {first['pair count']:,} ({first['people']:,}) | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        f"Change from {BASELINE}: an arm's mean FNMR minus {BASELINE}'s, in points, with its "
        f"95% interval over resampled {split} people.",
        "",
        "| Pairs | " + " | ".join(groups[1:]) + " |",
        "|---|" + "---|" * (len(groups) - 1),
    ]
    for name, rows in by_set:
        cells = [
            f"{100 * r['change']:+.1f} ({100 * r['95% interval'][0]:+.1f} to "
            f"{100 * r['95% interval'][1]:+.1f})"
            for _, r in rows.iloc[1:].iterrows()
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(cfg: DictConfig) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = cfg.gap
    groups = {BASELINE: list(g.runs), **{arm: list(runs) for arm, runs in g.arms.items()}}
    judged = {group: judge_group(runs, cfg, device) for group, runs in groups.items()}
    paths = judged[BASELINE][0]["paths"]
    if any(j["paths"] != paths for runs in judged.values() for j in runs):
        raise SystemExit("the runs scored different photos")
    tags = pd.read_parquet(g.tags).set_index("path").loc[paths].reset_index()
    labels = judged[BASELINE][0]["labels"]
    if not (tags["label"].to_numpy() == labels).all():
        raise SystemExit(f"{g.tags} labels these photos differently from the embeddings")
    i, j = same_person_pairs(labels)
    turn = slice_pairs(tags, i, j, g)["turn difference"]
    sets = {EVERY_PAIR: np.ones(len(i), bool)}
    sets |= {name: (turn == name).to_numpy() for name in turn.cat.categories}
    rejected = {group: np.stack([r["rejected"] for r in runs]) for group, runs in judged.items()}
    table = change_table(sets, labels[i], rejected, cfg.eval.n_resamples)

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = report(table, g.split, g.far)
    (out / f"arms_{g.split}.md").write_text(text + "\n")
    summary = {"split": g.split, "runs": groups, "rows": table.to_dict("records")}
    (out / f"arms_{g.split}.json").write_text(json.dumps(summary, indent=1))
    print(text)
    return table


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
