"""What share of the training photos show each of BFW's eight demographic groups, estimated.

CASIA-WebFace has no group labels, so a classifier estimates them. It's trained on BFW's photos and
the groups BFW's authors gave them, then applied to up to per_identity photos of each training
person. It's linear, on the features of DINOv2, a network trained on images of every kind. A face
recognition model's embeddings would be a worse choice: they are trained to tell people apart, and
those of people the model was trained on say more about who they are than about their group.

  A person's probabilities are the mean of their photos' log probabilities, raised to a power. The
  power is fitted on BFW people the classifier wasn't trained on, so that the probabilities are
  neither too sure nor too unsure.
  Most of the training people are White, so the few of them that the classifier puts in another
  group could outnumber the people who belong there. EM (Saerens et al., 2002) allows for this: it
  multiplies each group's probability by the group's share of people, and repeats until the shares
  the probabilities add up to are the ones they were multiplied by.

Three checks, each with a classifier trained on other people: BFW's people, a fold at a time; people
in both BFW and CASIA, from their CASIA photos; and the shares found for BFW's people when they are
weighted to have the shares estimated for the training people.

Only totals are saved, never one person's estimated group.

Reads what bfw.py saved in out_dir, for the doubtful photos and the people in both datasets, and
writes training_groups.md and training_groups.json there.

  uv run python -m face_verif_gen.training_groups out_dir=outputs/bfw
"""

import json
from pathlib import Path

import hydra
import numpy as np
import timm
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import Dataset

from face_verif_gen.bfw import BFW, GROUPS, SAVED, download, in_casia
from face_verif_gen.evaluate import dataset
from face_verif_gen.model import imagenet_scale
from face_verif_gen.verify import embed, pick_faces

# DINOv2 ViT-B/14 with registers as timm names it, at a pinned Hugging Face commit.
DINOV2 = "vit_base_patch14_reg4_dinov2.lvd142m"
DINOV2_HF = "timm/vit_base_patch14_reg4_dinov2.lvd142m@3b06466a5548c52b8b98822e1390987695fcbf82"


class Features(torch.nn.Module):
    """DINOv2's features of 112 x 112 faces: its class token, then the mean of its patches' tokens.
    It takes preprocess's [-1, 1] images."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            DINOV2,
            pretrained=pretrained,
            pretrained_cfg_overlay={"hf_hub_id": DINOV2_HF},
            img_size=112,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, torch.float16, enabled=x.device.type == "cuda"):
            tokens = self.backbone.forward_features(imagenet_scale(x))
        patches = tokens[:, self.backbone.num_prefix_tokens :]
        return torch.cat([tokens[:, 0], patches.mean(1)], dim=1)


class Classifier:
    """Multinomial logistic regression on standardised features x (n, d), with an L2 penalty on its
    weights. Each photo's loss counts weights (n,) times. Called on features, it gives each photo's
    log probability of each group."""

    def __init__(self, x: torch.Tensor, group: torch.Tensor, weights: torch.Tensor, l2: float):
        w = weights.to(x.dtype) / weights.sum()
        self.mean = w @ x
        self.sd = (w @ (x - self.mean) ** 2).sqrt().clamp(min=1e-6)
        x = (x - self.mean) / self.sd
        self.weight = torch.zeros(x.shape[1], len(GROUPS), device=x.device, requires_grad=True)
        self.bias = torch.zeros(len(GROUPS), device=x.device, requires_grad=True)
        # It stops when it has converged, after about 180 steps on BFW.
        optimiser = torch.optim.LBFGS(
            [self.weight, self.bias], max_iter=1000, history_size=10, line_search_fn="strong_wolfe"
        )

        def loss() -> torch.Tensor:
            optimiser.zero_grad()
            each = F.cross_entropy(x @ self.weight + self.bias, group, reduction="none")
            total = w @ each + l2 / 2 * (self.weight**2).sum()
            total.backward()
            return total

        optimiser.step(loss)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.log_softmax((x - self.mean) / self.sd @ self.weight + self.bias, dim=1)


def train(
    x: torch.Tensor, person: torch.Tensor, group: torch.Tensor, drawn: torch.Tensor, l2: float
) -> Classifier:
    """A classifier trained on each person drawn (P,) times. x and person are the photos' features
    and whose each is, and group each person's. Every person drawn counts the same, however many
    photos they have, and every group's people count the same in all."""
    of_group = torch.zeros(len(GROUPS), device=x.device).index_add_(0, group, drawn)
    weights = (drawn / of_group[group] / torch.bincount(person))[person]
    used = weights > 0
    return Classifier(x[used], group[person[used]], weights[used], l2)


def by_person(log_p: torch.Tensor, person: torch.Tensor) -> torch.Tensor:
    """(P, G): the mean of each person's photos' log probabilities (n, G)."""
    total = torch.zeros(int(person.max()) + 1, log_p.shape[1], dtype=torch.float64)
    total = total.to(log_p.device).index_add_(0, person, log_p.double())
    return total / torch.bincount(person)[:, None]


def fit_power(mean_log_p: torch.Tensor, group: torch.Tensor) -> float:
    """The power that makes people's probabilities fit their groups best: the lowest log loss."""
    powers = torch.logspace(-1, 1.5, 200).tolist()
    return min(powers, key=lambda power: float(F.cross_entropy(power * mean_log_p, group)))


def shares(
    p: torch.Tensor, weights: torch.Tensor | None = None, most: int = 20_000
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each group's share of the people (G,), and each person's probabilities given those shares
    (P, G), from the probabilities p (P, G) of a classifier trained on equal shares.
    weights: how many people each row of p stands for."""
    w = torch.ones(len(p), dtype=p.dtype, device=p.device) if weights is None else weights
    w = w / w.sum()
    found = torch.full_like(p[0], 1 / p.shape[1])
    for _ in range(most):
        given = p * found
        given = given / given.sum(1, keepdim=True)
        last, found = found, w @ given
        if float((found - last).abs().max()) < 1e-9:
            return found, given
    raise RuntimeError(f"the shares were still changing after {most:,} steps")


def held_out(
    x: torch.Tensor, person: torch.Tensor, group: torch.Tensor, folds: int, l2: float
) -> torch.Tensor:
    """(P, G): each person's mean log probabilities by a classifier trained on the other folds'
    people. Each group's people are spread evenly over the folds."""
    fold = torch.empty_like(group)
    for g in range(len(GROUPS)):
        members = (group == g).nonzero().squeeze(1)
        fold[members] = torch.arange(len(members), device=members.device) % folds
    found = torch.zeros(len(group), len(GROUPS), dtype=torch.float64, device=x.device)
    for k in range(folds):
        classifier = train(x, person, group, (fold != k).float(), l2)
        found[fold == k] = by_person(classifier(x), person)[fold == k]
    return found


def right(p: torch.Tensor, group: torch.Tensor) -> dict:
    """How many of the people have their likeliest group right, and its ethnicity and gender.
    GROUPS alternates men and women, two to an ethnicity."""
    guess = p.argmax(1)
    return {
        "people": len(group),
        "group": int((guess == group).sum()),
        "ethnicity": int((guess // 2 == group // 2).sum()),
        "gender": int((guess % 2 == group % 2).sum()),
    }


def report(summary: dict) -> str:
    """The Markdown table and the checks."""
    drawn = {key: np.array(summary["resamples"][key]) for key in ("people", "photos")}
    lines = [
        "# The training photos' demographic groups, estimated",
        "",
        f"The shares of CASIA-WebFace's {summary['training people']:,} training people and "
        f"{summary['training photos']:,} training photos in each of BFW's groups, with 95% "
        "intervals from resampling the BFW people the classifier is trained on.",
        "",
        "| Group | People | 95% interval | Photos | 95% interval |",
        "|---|---|---|---|---|",
    ]
    for g, name in enumerate(summary["groups"]):
        cells = []
        for key in ("people", "photos"):
            low, high = np.quantile(drawn[key][:, g], [0.025, 0.975])
            cells += [f"{summary[key][g]:.1%}", f"{low:.1%} to {high:.1%}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    held, both = summary["held out"], summary["in both"]
    recovered = ", ".join(
        f"{name} {found:.1%} for {true:.1%}"
        for name, found, true in zip(
            summary["groups"], summary["recovered"], summary["people"], strict=True
        )
    )
    lines += [
        "",
        "Checks, each with a classifier trained on other people:",
        "",
        f"- Of BFW's {held['people']} people, {held['group']} are put in the right group, "
        f"{held['ethnicity']} in one of the right ethnicity and {held['gender']} in one of the "
        "right gender.",
        f"- Of the {both['people']} people also in CASIA-WebFace, from their photos there, "
        f"{both['group']} are put in the right group, {both['ethnicity']} in one of the right "
        f"ethnicity and {both['gender']} in one of the right gender.",
        f"- Weighting BFW's people to the shares above, the method finds: {recovered}.",
    ]
    return "\n".join(lines)


def run(cfg: DictConfig) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev, settings, out = cfg.eval, cfg.eval.training_groups, Path(cfg.out_dir)
    saved = torch.load(out / SAVED, weights_only=True)
    faces = BFW(download(cfg))
    if faces.people.tolist() != saved["people"]:
        raise SystemExit(f"{out / SAVED} holds other photos' embeddings: run bfw.py again")
    model = Features().to(device).eval()

    def features(photos: Dataset, rows: np.ndarray, workers: int = ev.num_workers) -> torch.Tensor:
        return embed(model, photos, rows, device, ev.batch_size, workers, unit=False)

    clear = (~saved["doubtful"]).nonzero().squeeze(1).numpy()
    x = features(faces, clear)
    names, person = np.unique(faces.people[clear], return_inverse=True)
    person = torch.as_tensor(person, device=device)
    folders = list(GROUPS)
    group = torch.tensor([folders.index(name.split("/")[0]) for name in names], device=device)
    everyone = torch.ones(len(names), device=device)

    # Check 1, and the power the other steps use.
    unseen = held_out(x, person, group, settings.folds, settings.l2)
    power = fit_power(unseen, group)
    unseen = (power * unseen).softmax(1)

    # Check 2.
    casia = {split: dataset(cfg, split) for split in ("train", "val", "test")}
    shared = np.isin(names, list(in_casia(saved, ev.bfw.same_person)))
    theirs, whose = [], []
    for k, name in enumerate(names[shared]):
        _, split, label = saved["nearest"][name]
        rows = np.flatnonzero(casia[split].labels == label)[: ev.per_identity]
        theirs.append(features(casia[split], rows, workers=0))
        whose += [k] * len(rows)
    shared = torch.as_tensor(shared, device=device)
    classifier = train(x, person, group, (~shared).float(), settings.l2)
    both = by_person(classifier(torch.cat(theirs)), torch.as_tensor(whose, device=device))

    # The training people.
    labels = casia["train"].labels
    picked = pick_faces(labels, ev.per_identity, ev.face_seed)
    training, trainee = features(casia["train"], picked), torch.as_tensor(labels[picked])
    trainee = trainee.to(device)
    photos = torch.as_tensor(np.bincount(labels), dtype=torch.float64, device=device)

    def estimate(drawn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each group's share of the training people and of their photos."""
        classifier = train(x, person, group, drawn, settings.l2)
        of_people, given = shares((power * by_person(classifier(training), trainee)).softmax(1))
        return of_people, photos @ given / photos.sum()

    people_share, photo_share = estimate(everyone)
    generator, resampled = torch.Generator().manual_seed(0), {"people": [], "photos": []}
    for _ in range(settings.n_resamples):
        drawn = torch.zeros(len(names))
        for g in range(len(GROUPS)):  # as many people from each group as it has
            members = (group.cpu() == g).nonzero().squeeze(1)
            again = members[torch.randint(len(members), (len(members),), generator=generator)]
            drawn.index_add_(0, again, torch.ones(len(again)))
        for key, found in zip(resampled, estimate(drawn.to(device)), strict=True):
            resampled[key].append(found.tolist())

    # Check 3.
    as_uneven = (people_share / torch.bincount(group))[group]
    summary = {
        "groups": list(GROUPS.values()),
        "people": people_share.tolist(),
        "photos": photo_share.tolist(),
        "training people": len(photos),
        "training photos": int(photos.sum()),
        "power": power,
        "held out": right(unseen, group),
        "in both": right(both, group[shared]),
        "recovered": shares(unseen, as_uneven)[0].tolist(),
        "resamples": resampled,
    }
    text = report(summary)
    (out / "training_groups.md").write_text(text + "\n")
    (out / "training_groups.json").write_text(json.dumps(summary, indent=1))
    print(text)
    return summary


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
