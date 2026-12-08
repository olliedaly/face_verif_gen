# face_verif_gen
## Face verification trained from scratch, tested for failure modes, and improved with generated data.

A face verification model answers one question: are these two photos the same person? It turns
each photo into an embedding and accepts the pair when the cosine between the two embeddings is
above a threshold. Set the threshold strictly, so only 1 pair of different people in 100,000 gets
through (FAR 1e-5), and ArcFace models can collapse: photos too poor to recognise anyone in,
of different people, land close together, match each other, and force the threshold so high that
almost no genuine pair clears it. This is the **unreadable-face cluster**
([Deng et al., WACV 2023](https://openaccess.thecvf.com/content/WACV2023/papers/Deng_Harnessing_Unrecognizable_Faces_for_Improving_Face_Recognition_WACV_2023_paper.pdf)).

[i_use_arc_btw](https://github.com/olliedaly/i_use_arc_btw) found it in a DINOv2 model trained
with ArcFace, and not with softmax. This project asks whether the pretrained DINOv2 backbone or
the ArcFace loss causes it. It trains twelve models: two backbones (IResNet-18 from scratch,
DINOv2 ViT-S/14 fine-tuned) times two heads (softmax, ArcFace) times three seeds, all on
CASIA-WebFace, and tests them on 1,000 people none of them saw in training.

**The answer: the loss.** ArcFace forms the cluster on both backbones; softmax forms it on
neither.

A second part (M7) finds the same-person pairs IResNet-18 ArcFace most often fails to match,
those whose head turns differ by 40° or more, and retrains it with generated photos of turned
heads. On test, the share of those pairs it fails to match falls from 69.4% to 66.5%; the same
number of generated photos of near-frontal heads changes nothing there
([details](#a-weakness-and-generated-photos-that-fix-part-of-it)).

## Results on test

Test was opened once for these twelve models, after every setting and analysis had been fixed on
val. Thresholds are chosen on val and applied to test, as a deployed system sets its threshold
before meeting its users. **TAR** is the share of same-person pairs accepted, **FAR** the share
of different-person pairs accepted, and **FNMR**, the share of same-person pairs rejected, is
1 − TAR. Each number is the mean of three seeds; a range in brackets is the smallest and largest
seed.

![ROC curves on test](docs/img/roc_test.png)

The curves set each threshold on test itself. The table below uses val's thresholds, which let
slightly more impostors through on test than their target (1.2 to 1.8 times as many at FAR
1e-5), so its TARs at FAR 1e-5 are a little higher than the curves'.

| TAR at | FAR 1e-3 | FAR 1e-4 | FAR 1e-5 |
|---|---|---|---|
| IResNet-18, softmax | 70.3% | 57.5% | **45.0%** |
| IResNet-18, ArcFace | **73.9%** | 54.3% | 1.7% [0.7%, 2.2%] |
| DINOv2, softmax | 61.8% | 46.9% | 34.3% |
| DINOv2, ArcFace | 71.7% | **58.9%** | 38.3% [30.6%, 44.0%] |

ArcFace is ahead at FAR 1e-3 on both backbones. At FAR 1e-5, IResNet-18 ArcFace collapses to
1.7% against softmax's 45.0%; DINOv2 ArcFace stays ahead of softmax (38.3% against 34.3%) but
varies widely between seeds.

### Two fixes

Neither retrains the model; both change only how a pair's cosine becomes a decision, and both
are built from training photos.

- **Unsure rule** (Deng et al.): ruin 9,072 training photos, one per training person, by
  shrinking, blurring or half covering them, and average their embeddings: the model's "can't
  tell who this is" direction. Flag the 1% of photos closest to it as unreadable, and reject any
  pair containing one.
- **Cohort normalisation** (AS-norm, from speaker verification): rescale each pair's cosine by
  how readily each of its photos matches 18,144 training photos of strangers.

| TAR at FAR 1e-5 | As is | Unsure rule | Cohort normalisation |
|---|---|---|---|
| IResNet-18, softmax | 45.0% | 44.4% | 46.8% |
| IResNet-18, ArcFace | 1.7% | 52.8% | **54.7%** |
| DINOv2, softmax | 34.3% | 34.2% | 35.2% |
| DINOv2, ArcFace | 38.3% | 46.9% | 48.0% |

With either fix, ArcFace beats softmax at every FAR on both backbones. The best model at FAR 1e-5
is IResNet-18 ArcFace with cohort normalisation.

### The cluster: ArcFace forms it, softmax doesn't

Deng et al. call the cluster UI, for unrecognisable identity. Three measures of it:

- **UI tightness:** how much closer ruining photos pulls photos of different people together:
  the mean cosine between ruined photos of different people, minus the same for the clean
  photos.
- **UI share:** of the different-person pairs at or above the FAR 1e-5 threshold, the share
  that contains a photo the unsure rule flags as unreadable. With no cluster it would be a few
  percent by chance.
- **Lift:** the points of TAR at FAR 1e-5 each fix adds. Here each threshold is set on test
  itself, so the lifts differ slightly from the differences in the table above, which uses
  val's thresholds.

| | UI tightness | UI share | Unsure rule lift | Cohort normalisation lift |
|---|---|---|---|---|
| IResNet-18, softmax | +0.30 | 3.8% | −0.5 points | +3.5 points |
| IResNet-18, ArcFace | +0.72 | 100% | **+52.4 points** | **+54.6 points** |
| DINOv2, softmax | +0.35 | 0.5% | −0.1 points | +2.7 points |
| DINOv2, ArcFace | +0.59 | 71% [49%, 94%] | +11.8 [5.2, 22.8] | +12.9 [6.4, 24.0] |

On IResNet-18, ArcFace's different-person pairs at or above the FAR 1e-5 threshold are made of
only about 100 photos, every one flagged unreadable, and both photos are flagged in every pair.
Softmax's are spread over about 2,400 photos. Every ArcFace-minus-softmax difference on
IResNet-18 counts under the seed rule (all nine seed pairings the same sign, and the mean bigger
than the largest gap between seeds), except TAR at FAR 1e-4. On DINOv2 the cluster is weaker and
varies between seeds: UI tightness and UI share count, the fix lifts don't.

**What the top pairs look like.** I looked at each combination's 24 highest-scoring
different-person pairs on val, for one seed each, in a private notebook that isn't committed:
CASIA's licence doesn't allow publishing its faces.
- **ArcFace, both backbones:** every photo is unreadable, and the unsure rule flags every one.
  IResNet-18's 24 pairs are built from only 9 photos and DINOv2's from 13; 5 photos are in both.
- **Softmax, both backbones:** mostly not look-alikes but mislabelled photos: one person's
  photo filed under someone else, matching the photos of the person it shows. On IResNet-18,
  12 of the 24 pairs are a single photo filed under person #311 matched with 12 photos of #221,
  and the same photo is in DINOv2's top pairs too. So mislabelled data, not the model, sets
  softmax's very highest impostor scores.

**Why ArcFace and not softmax: an explanation that fits the measurements, not a proof.** ArcFace
adds a margin of 0.5 radians (28.6°) to the angle between a photo and its own identity. Once that
angle passes (180° − 28.6°) / 2 = 75.7°, moving the photo away from every identity at once lowers
the loss. An unreadable photo can't get close to its own identity (M4 measured ruined photos at
about 89° from theirs), so every unreadable photo is pushed the same way, to the place furthest
from all identities, and they gather there. Softmax has no margin, so the same point is at 90°,
which unreadable photos don't pass.

### Beyond one FAR

Seven further views of the same models (`extras.py`, `robustness.py`):

- **The equal error rate ranks the models nearly the other way round.** It reads the curve
  where FAR = FNMR, about 10%; IResNet-18 softmax has the best (9.4%) and IResNet-18 ArcFace
  among the worst (10.1%). The curves cross, so a model must be judged at the FAR it's deployed
  at. ![DET curves on test](docs/img/det_test.png)
- **Few photos behind the strictest numbers.** At FAR 1e-5, IResNet-18 ArcFace's 3,268 false
  accepts on test come from 106 photos of 93 people. That's why the intervals resample people,
  not pairs.
- **Val's thresholds drift on test, most at the strictest FAR.** The FAR they reach on test is
  1.0 to 1.1 times the target at 1e-3, and 1.2 to 1.8 times at 1e-5 (up to 2.1 for one seed).
- **LFW barely separates the models.** Every model scores 98.2% to 99.2%, so differences are
  under 0.7 points. The cross-pose and cross-age benchmarks spread them by 2 to 7 points, and
  show DINOv2 ArcFace beating IResNet-18 ArcFace on cross-pose CPLFW (87.7% against 85.6%),
  which LFW hides.
- **In identification, ArcFace wins.** With one photo of each of 1,000 test people enrolled,
  rank-1 accuracy is 73.8% (IResNet-18 ArcFace), 70.1% (DINOv2 ArcFace), 69.3% (IResNet-18
  softmax) and 59.6% (DINOv2 softmax). Closed-set identification has no threshold, so the cluster
  barely matters there.
- **Poor photos: ArcFace fails unsafe, softmax fails safe.** Each pair has one photo as it is and
  one blurred, shrunk, JPEG-compressed or partly covered, at rising severity. With val's clean
  threshold kept, as a deployed system would, softmax accepts fewer impostors as photos get worse
  (FAR down to 5e-6 against a target of 1e-4). ArcFace accepts more: IResNet-18 ArcFace's FAR
  rises to 1.1e-2, about 110 times the target, consistent with a degraded photo joining the
  cluster and matching other people's unreadable photos. With the threshold reset to hold FAR at
  1e-4, IResNet-18 ArcFace's TAR falls from 50% to 0% at blur sigma 2, while softmax keeps 39%.
  ![Robustness on test](docs/img/x7_robustness_test.png)
- **Embedding length is a quality signal in only one model.** IResNet-18 ArcFace's embeddings
  shrink as photos get worse (to 0.41 of the clean length at JPEG quality 5), but grow again for
  the worst (1.5 times when shrunk to 8 pixels). The other three barely shrink, except
  IResNet-18 softmax under the grey square (0.68).

## A weakness, and generated photos that fix part of it

M7 asks whether generated training photos can fix a specific weakness. It studies IResNet-18
ArcFace with cohort normalisation, the best combination above, at FAR 1e-4. With cohort
normalisation its three seeds' FNMR on val agree within 0.2 points, so a change of a few points
stands out from the differences between seeds. Here FNMR is called the **miss rate**.

**Finding the weakness, on val.** Every val photo was tagged with its head turn (from the
head-pose model 6DRepNet), sharpness and brightness, none of which depend on the face model.
Same-person pairs were then grouped four ways, into 18 groups in all:

- **Turn difference:** how much further one photo's head is turned than the other's, left and
  right counted alike, cut at 10°, 20°, 30° and 40°.
- **Sharpness of the blurrier photo, brightness of the darker photo, and brightness of the
  brighter photo,** each cut at fixed shares of the photos, such as the blurriest 5%.

The rule picks the group whose miss rate rises most above the miss rate of all same-person
pairs. A group qualifies if it has at least 600 pairs from 50 people, its rise is positive for
every seed, and it keeps more than half its rise without the pairs containing a photo the unsure
rule flags. The rule was fixed before any group's miss rate was computed. It picked turn
differences of 40° or more: a miss rate of 69% against 36% for all pairs. The miss rate rises
steadily with turn difference: 26% under 10°, then 33%, 41%, 51% and 69% at 40° or more.

**The fix.** IResNet-18 ArcFace was retrained with 89,680 photos added to its 422,091 training
photos, about 10 per training person. Three **arms** of the experiment differ only in the photos
added, and each was trained with three seeds. Head turns are 6DRepNet's readings.

| Added photos | From | Median head turn |
|---|---|---|
| Turned generated | [Vec2Face+](https://github.com/HaiyuWu/Vec2Face_plus), from each person's 10 least-turned photos, asked for a turned head | 67° |
| Ordinary generated | Vec2Face+, from the same photos, asked for a frontal or slightly turned head | 7° |
| Turned real | Real training photos turned 40° or more, repeated: each person's own, or other people's for the 1,702 people with none | 55° |

Ordinary generated separates the turn from anything else generated photos bring. Turned real
tests whether showing the existing turned photos more often is enough.

**Result on test**, opened once for M7, after the comparison had been fixed on val. Each number
is the mean of three seeds, each at its own val threshold. The baseline is the three IResNet-18
ArcFace runs above, trained without added photos.

| | Baseline | Turned generated | Ordinary generated | Turned real |
|---|---|---|---|---|
| Miss rate, all same-person pairs | 34.5% | 33.8% | 33.7% | 37.3% |
| Miss rate, turn difference 40° or more | 69.4% | **66.5%** | 69.3% | 72.8% |
| CPLFW accuracy | 85.6% | 86.2% | 85.7% | 85.4% |

- **Turned generated photos lower the miss rate on the weakness by 2.8 points** (95% interval
  over resampled people −3.5 to −2.2; on val −2.4). Ordinary generated photos change it by −0.1
  (−0.6 to +0.4), so the gain comes from the turn. On CPLFW, a benchmark of cross-pose pairs,
  every turned-generated run scores above every baseline run.
- **The fix is partial.** Pairs whose turns differ by 40° or more are still missed 33 points
  more often than pairs overall.
- **Repeating real turned photos makes every turn-difference group worse**, by 2 to 4 points.
  Why was not tested.

Every group, the rule and the full tables are in [predictions.md](predictions.md#m7).

## Predictions against outcomes

[predictions.md](predictions.md) was committed before any M5 run. Two of its measures aren't
used above. **Culprit overlap** is the share of a run's 450 highest-scoring different-person
pairs on val that include a photo from the same pairs of a reference run, DINOv2 ArcFace seed 0.
**Emergence** is UI tightness measured after every training epoch, on 2,000 val photos. The M5
predictions against test:

| Prediction | Outcome | Held? |
|---|---|---|
| ArcFace clusters and softmax doesn't, so the loss drives it | On both backbones | Yes |
| Softmax: UI share near 2% | 3.8% (IResNet-18), 0.5% (DINOv2) | Yes |
| Softmax: UI tightness low | +0.30 and +0.35, lower than ArcFace's +0.72 and +0.59 but not near 0: ruining photos pulls them together under any loss | Partly; "low" had no number |
| Softmax: unsure rule about 0, cohort normalisation small and positive | −0.5 and −0.1 points; +3.5 and +2.7 | Yes |
| IResNet-18 ArcFace: high UI tightness and share, large lifts like M4's | +0.72, 100%, +52 and +55 points | Yes |
| DINOv2 ArcFace: large lifts, as in i_use_arc_btw | +12 and +13 points, from 5 to 24 by seed | Partly: smaller, and seed-dependent |
| Culprit overlap: some, not all | ArcFace's top pairs involve the reference's photos in 63% to 68% of pairs; softmax's in 6% to 9% (on val) | Yes |
| Emergence: early for ArcFace, softmax low throughout | ArcFace pulls ahead from epoch 2 or 3; softmax stays at 0.3 to 0.46 | Partly: the epoch-1 value I cited is the same for both heads |
| Seeds land close together | Yes for IResNet-18; no for DINOv2 ArcFace (TAR at FAR 1e-5 from 30.6% to 44.0%) | Partly |

One measure was changed after seeing val and before test, and the change is logged in
predictions.md: culprit overlap counts pairs rather than photos.

M7 made no predictions. Its rule for picking the weakness was fixed in predictions.md before any
group's miss rate was computed, and every later change of plan is logged there.

## Limits

- **One dataset, and a small one.** CASIA-WebFace has about 490,000 photos of 10,572 people, and
  an estimated 9% to 13% are of the wrong person. Larger datasets may form the cluster
  differently.
- **Mislabelled photos set part of softmax's strict threshold.** Its top different-person
  pairs are mostly one person's photo filed under someone else (see
  [What the top pairs look like](#the-cluster-arcface-forms-it-softmax-doesnt)), so its TAR at
  FAR 1e-5 is probably understated. ArcFace has the same photos, but its cluster scores higher.
- **The backbone comparison isn't clean.** DINOv2 was fine-tuned for 10 epochs with
  i_use_arc_btw's recipe; IResNet-18 was trained from scratch for 26 epochs with AdaFace's. So
  "backbone" here also covers pretraining, optimiser and schedule.
- **Three seeds per combination.** The seed rule is strict but coarse, and DINOv2 ArcFace's
  spread suggests three may be too few there.
- **Unreadable photos are stood in for by ruined ones.** The unsure direction and UI tightness
  use photos ruined on purpose; naturally unreadable photos may differ.
- **The degradations are synthetic.** The poor-photo tests blur, shrink, compress and cover
  photos in code; real captures fail in other ways too.
- **M7 tries one fix on one model.** One generator, one amount of added photos (about 10 per
  person) and only IResNet-18 ArcFace. Head turn is 6DRepNet's reading, which underestimates
  large turns: a profile, truly about 90°, reads as about 61°.
- **Why ArcFace clusters is explained, not proven.** The explanation, that ArcFace's margin
  pushes unreadable photos away from every identity at once so they gather in one place, is in
  [The cluster](#the-cluster-arcface-forms-it-softmax-doesnt) above, and in more detail with
  M4's angle measurements in [predictions.md](predictions.md). It fits those measurements, but
  no experiment here isolates it.

## Method

- **Data:** CASIA-WebFace, split by person: 9,072 people for training, 500 for val and 1,000
  for test, as in i_use_arc_btw ([datasheet](docs/casia_datasheet.md)). Up to 20 photos per
  person are scored, so the few with hundreds don't decide TAR: 177 million pairs on test.
- **IResNet-18:** written here, trained from scratch with AdaFace's recipe (SGD with momentum
  0.9, learning rate 0.1 for 512 photos a step, weight decay 5e-4, 26 epochs, the rate cut 10x at
  epochs 12, 20 and 24, horizontal flips) plus one epoch of warmup. Its benchmark scores match
  AdaFace's published IResNet-18 on CASIA-WebFace (93.1% average, against 92.8%).
- **DINOv2:** ViT-S/14 with a linear and BatchNorm neck, fine-tuned by i_use_arc_btw's code at
  its settings. The retrained seed 0 runs match i_use_arc_btw's original training logs exactly.
- **Heads:** softmax (a linear layer, no bias) and ArcFace (s = 64, m = 0.5). Only the
  embedding is kept after training.
- **M7:** head turn from 6DRepNet's released weights (MIT licence); sharpness is the variance of
  the Laplacian over the face, brightness its mean grey level. A generated photo was kept only if
  6DRepNet read the intended turn and Vec2Face+'s own face model still matched it to the photo it
  was made from.
- **Evaluation:** every pair of scored photos; TAR at FAR with 95% intervals from resampling
  people 1,000 times; thresholds from val. Two combinations' difference counts only if all nine
  pairings of their seeds agree in sign and the mean beats the largest gap between seeds. M7
  instead gives each change a 95% interval from resampling people.

## Rerun everything

```bash
uv sync
uv run python -m face_verif_gen.prepare_data   # CASIA-WebFace at a pinned commit, split by person

# M4: IResNet-18, ArcFace, seed 0
run=outputs/2026-11-25/09-14-23-m4-arcface-seed0
uv run python -m face_verif_gen.train out_dir=$run
uv run python -m face_verif_gen.evaluate eval.weights=$run/model.pt out_dir=$run/eval-val
uv run python -m face_verif_gen.benchmarks eval.weights=$run/model.pt out_dir=$run/benchmarks

# M5: the other eleven runs, then the comparison on val
bash scripts/m5_iresnet.sh
bash scripts/m5_dinov2.sh ../i_use_arc_btw   # trains with i_use_arc_btw's code
uv run python -m face_verif_gen.compare      # the twelve runs in configs/compare/m5.yaml

# M6: the extras on val, then everything once on test
bash scripts/m6.sh val
bash scripts/m6.sh test

# M7: tag the photos, find the weakness on val, build each arm's added photos, retrain,
# compare the arms on val, then once on test
uv run python -m face_verif_gen.tags out_dir=outputs/m7                  # val
uv run python -m face_verif_gen.tags gap.split=train out_dir=outputs/m7  # train
uv run python -m face_verif_gen.slices out_dir=outputs/m7
uv run python -m face_verif_gen.m7_data gap.step=references out_dir=outputs/m7
(cd ../vec2face_plus && .venv/bin/python "$OLDPWD/scripts/m7_vec2face.py" "$OLDPWD/data/m7")
uv run python -m face_verif_gen.m7_data gap.step=select out_dir=outputs/m7
bash scripts/m7.sh
uv run python -m face_verif_gen.arms out_dir=outputs/m7/arms
bash scripts/m7_test.sh
```

M7's generated photos come from [Vec2Face+](https://github.com/HaiyuWu/Vec2Face_plus), cloned
next to this repo, with its own environment and weights as its README describes.

Results land in `outputs/m6/<split>/`: `compare/compare_<split>.md` for TAR and the cluster
measures, `extras_<split>.md` for the equal error rate, error counts, threshold drift,
benchmarks and identification, and `robustness_<split>.md` for the poor-photo tests and
embedding length, each with its JSON and figures. M7's are in `outputs/m7/`: `slices_val.md` for
the weakness and `arms/arms_<split>.md` for the comparison. Every number is rebuilt from each
run's saved embeddings, so a metric can be changed and rescored without the models. The results
were made on an NVIDIA RTX 5060 Ti 16 GB with driver 615.78.08, PyTorch 2.14.1 built for CUDA
13.0, and Python 3.13.15 on Linux; another GPU may give slightly different numbers.

## Data

CASIA-WebFace: where it comes from, its licence and its known problems are in the
[datasheet](docs/casia_datasheet.md).

## Data loading

Training images per second with no model attached, from `benchmark_loader.py`: two epochs through
the whole training split (422,091 images) in shuffled order, batches of 256, 8 workers. Median of
three runs on a Ryzen 5 7600 with 30 GB of RAM, 16 to 17 GB of it free, and a SATA SSD (LUKS,
btrfs).

| Source | Training split on disk | Epoch 1 (from disk) | Epoch 2 |
|---|---:|---:|---:|
| PNGs, decoded with Pillow | 8.2 GB | 8,900 | 18,600 |
| uint8 array, one read per image | 15.9 GB | 8,300 | 12,500 |

Epoch 1 starts with the files dropped from the page cache. By epoch 2 the PNGs are in RAM, but the
array is too big to stay there, so much of it is read from disk again. So from the second epoch on,
the PNGs are faster here; the array only wins on a machine with RAM to cache 16 GB. One of the
three PNG first epochs ran at 2,860, for a reason not yet found; the other two ran at about 9,000.

In an earlier test on 50,000 images, reading the array through a memmap gave only 800 images/s
from disk: page faults on random rows made Linux read about 2 MB of the file per 37 KB image.
