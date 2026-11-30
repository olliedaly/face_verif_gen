"""The cluster metrics: does a model put unreadable photos of different people close together?

UI tightness: mean cosine between ruined photos of different people, minus the same for the
  clean photos. Unlike a fixed cut-off, comparable across models.
UI share: of the impostor pairs at or above the FAR 1e-5 threshold, the share that include a
  photo the unsure rule flags.
Top impostor pairs: those same pairs, broken down: how many photos they involve, how many of
  those the unsure rule flags, the share of pairs with both photos flagged, and their cosines.
Fix lift: TAR gained at FAR 1e-5 by the unsure rule and by cohort normalisation (evaluate.py).
Culprit overlap: the share of a model's top 450 val impostor pairs that include one of a reference
  run's culprit photos, the photos in its own top 450; a photo counts once for every pair it is in.
Emergence: UI tightness after every epoch, on a fixed probe set (train.py).
"""

import torch


@torch.inference_mode()
def mean_impostor_cosine(emb: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean cosine over every pair of photos of different people, exactly, without forming pairs.

    The sum of e_i . e_j over all ordered pairs (i, j), i = j included, is |sum of e|^2. Over one
    person's pairs it is |sum of their e|^2. The difference is the sum over impostor pairs.
    """
    emb = emb.double()
    per_person = torch.zeros(
        int(labels.max()) + 1, emb.shape[1], dtype=emb.dtype, device=emb.device
    )
    per_person.index_add_(0, labels, emb)
    total = emb.sum(0)
    impostor_sum = total @ total - (per_person * per_person).sum()
    counts = torch.bincount(labels).double()
    n_impostor = len(emb) ** 2 - (counts * counts).sum()  # ordered pairs, as the sum is
    return float(impostor_sum / n_impostor)


def ui_tightness(clean: torch.Tensor, ruined: torch.Tensor, labels: torch.Tensor) -> float:
    """How much closer ruined photos of different people are than clean ones, in mean cosine."""
    return mean_impostor_cosine(ruined, labels) - mean_impostor_cosine(clean, labels)


@torch.inference_mode()
def impostor_pairs_above(
    emb: torch.Tensor, labels: torch.Tensor, threshold: float, chunk: int = 256
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every impostor pair (i < j) with cosine >= threshold: i, j and the cosine, as 3 tensors."""
    n = len(emb)
    columns = torch.arange(n, device=emb.device)
    found = []
    for start in range(0, n, chunk):
        rows = columns[start : start + chunk]
        cosines = emb[rows] @ emb.T
        accepted = cosines >= threshold
        accepted &= (columns[None] > rows[:, None]) & (labels[rows, None] != labels[None])
        r, c = accepted.nonzero(as_tuple=True)
        found.append((rows[r], c, cosines[r, c]))
    return tuple(torch.cat(parts) for parts in zip(*found, strict=True))


def ui_share(
    emb: torch.Tensor, labels: torch.Tensor, threshold: float, unsure: torch.Tensor, chunk=256
) -> float:
    """Of the impostor pairs with cosine >= threshold, the share with an unsure photo in them.

    0 when no impostor pair reaches the threshold.
    """
    i, j, _ = impostor_pairs_above(emb, labels, threshold, chunk)
    return float((unsure[i] | unsure[j]).float().mean()) if len(i) else 0.0


def top_pairs(
    emb: torch.Tensor, labels: torch.Tensor, threshold: float, unsure: torch.Tensor, chunk=256
) -> dict:
    """The impostor pairs with cosine >= threshold, broken down. With none, their count is 0 and
    every other entry None."""
    i, j, cosines = impostor_pairs_above(emb, labels, threshold, chunk)
    if not len(i):
        keys = ("photos", "photos flagged unsure", "share with both photos unsure", "cosines")
        return {"pairs": 0} | dict.fromkeys(keys)
    photos = torch.cat([i, j]).unique()
    return {
        "pairs": len(i),
        "photos": len(photos),
        "photos flagged unsure": int(unsure[photos].sum()),
        "share with both photos unsure": float((unsure[i] & unsure[j]).float().mean()),
        "cosines": [float(cosines.min()), float(cosines.max())],
    }


@torch.inference_mode()
def top_impostor_pairs(
    emb: torch.Tensor, labels: torch.Tensor, n_pairs: int, chunk: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """The n_pairs highest-cosine impostor pairs, as two tensors of indices into emb."""
    n = len(emb)
    columns = torch.arange(n, device=emb.device)
    values, pairs = [], []
    for start in range(0, n, chunk):
        rows = columns[start : start + chunk]
        s = emb[rows] @ emb.T
        not_impostor = (labels[rows, None] == labels[None]) | (columns[None] <= rows[:, None])
        s[not_impostor] = -torch.inf
        # A chunk can't hold more of the overall top n_pairs than its own top n_pairs.
        v, flat = s.flatten().topk(min(n_pairs, s.numel()))
        keep = v > -torch.inf
        values.append(v[keep])
        pairs.append(torch.stack([rows[flat[keep] // n], flat[keep] % n], dim=1))
    top = torch.cat(values).topk(min(n_pairs, sum(len(v) for v in values))).indices
    i, j = torch.cat(pairs)[top].T
    return i, j


def culprit_overlap(i: torch.Tensor, j: torch.Tensor, in_reference: torch.Tensor) -> float:
    """The share of the pairs (i[k], j[k]) with a photo in the reference's culprit photos."""
    return float((in_reference[i] | in_reference[j]).float().mean())
