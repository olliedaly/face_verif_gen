# Predictions for M5

I wrote this before running any M5 model. It fixes the runs, the metrics, how I decide whether a
difference is real, and what I expect each model to show. If I change anything here after the
first M5 run, I add a dated entry under [Changes](#changes) saying what changed and why.

## The question

A face recognition model can't tell who is in a photo that is blurred, tiny, side-on or partly
covered. Ideally it would place such photos anywhere, matching nobody in particular. Instead, many
models place all of them close together, whoever is in them. Two unreadable photos of different
people then look like the same person to the model. I call this the unreadable-face cluster.

In my earlier project, i_use_arc_btw, I fine-tuned DINOv2 (a general-purpose image model) on
faces, once with a softmax head and once with an ArcFace head. The ArcFace model formed the
cluster and the softmax model didn't. This project asks whether DINOv2 was the cause. I train the
same two heads on IResNet-18, a standard face recognition network, from random weights instead,
and run every combination with three seeds: twelve runs.

| Backbone | Softmax | ArcFace (s = 64, m = 0.5) |
|---|---|---|
| DINOv2 ViT-S/14, fine-tuned | seeds 0, 1, 2 | seeds 0, 1, 2 |
| IResNet-18, from scratch | seeds 0, 1, 2 | seeds 0 (M4's run), 1, 2 |

The original DINOv2 checkpoints are gone, so I retrain all six DINOv2 runs with i_use_arc_btw's
code at commit `0b31e2d`, changed only to take the seed as an option.

Swapping the backbone changes more than DINOv2. It also changes the pretraining, the architecture
(ViT to CNN), how pixels are scaled (ImageNet's mean and spread, or to [−1, 1]), the embedding
size (384 to 512 numbers), the number of epochs and the optimiser. Both take the same 112 × 112
aligned faces. So any difference I find is between a standard face recipe and my DINOv2
fine-tune, not DINOv2 alone.

## Terms

- **Embedding and cosine:** the model turns each photo into a list of numbers of length 1, its
  embedding. Two photos are compared by the cosine between their embeddings: 1 means the model
  sees them as identical, and 0 means unrelated.
- **Genuine and impostor pairs:** a genuine pair is two photos of the same person; an impostor
  pair is two photos of different people.
- **TAR at FAR:** the model says "same person" when a pair's cosine is at or above a threshold.
  FAR (false accept rate) is the share of impostor pairs accepted, and TAR (true accept rate) the
  share of genuine pairs accepted. TAR at FAR 1e-5 is the TAR when the threshold is set so that 1
  in 100,000 impostor pairs gets through. On val's 45 million impostor pairs, that is the top 450
  or so, so a few photos can decide where the threshold sits.
- **UI (unrecognisable identity):** Deng et al.'s name for the cluster. Photos nobody could
  identify behave as if they were one extra person.
- **The "can't tell who this is" direction:** I ruin 9,072 training photos, one per training
  person, so badly that no one could say who is in them, and average their embeddings. A
  photo's cosine with that average says how much the model treats it as unreadable.
- **The unsure rule** (Deng et al.): flag the 1% of photos closest to that direction as unsure,
  and reject any pair containing an unsure photo, however high its cosine.
- **Cohort normalisation** (AS-norm, from speaker verification): compare each photo with a fixed
  set of 18,144 training photos, the cohort. The mean and spread of its 300 highest cosines
  there show how readily that photo matches strangers. A pair's new score is how many standard
  deviations its cosine sits above each photo's usual match with strangers, averaged over the two
  photos. Unreadable photos match strangers widely, so their high cosines count for less.
- **Softmax and ArcFace heads:** during training, a head scores each photo against every
  training person, and the loss rewards scoring the right person highest. Softmax is a plain
  classifier. ArcFace also adds a margin of 0.5 radians (about 29°) to the angle between a photo
  and its own person, so the model has to beat every other person by that margin. After
  training the head is thrown away and only the embedding is used.
- **Seed:** the number that sets a run's random choices: its starting weights, the order of its
  photos and its flips. Runs that differ only in seed show how much a result moves by chance.

## What I already know

- **Deng et al. (WACV 2023):** the cluster formed early in training, in ResNet-34 to ResNet-101
  models trained from scratch with CosFace, sub-center ArcFace, softmax with centre loss and
  L2-softmax. None used plain softmax or DINOv2, and all trained on much more data than
  CASIA-WebFace.
- **i_use_arc_btw, DINOv2, seed 0:**
  - ArcFace's 450 highest-scoring val impostor pairs involved just 51 photos, with cosines up
    to 0.96. Its threshold for FAR 1e-5 had to rise to 0.666 to keep them out, so most genuine
    pairs fell below it.
  - The unsure rule and cohort normalisation each lifted ArcFace's test TAR at FAR 1e-5 by
    about 25 points, from 23.1% to 47.8% and 48.8%.
  - Neither fix moved softmax by more than 3 points. Unreadable photos weren't what set its
    threshold, so removing them changed little.
- **M4, IResNet-18, ArcFace, seed 0, on val** (500 people, 9,492 photos):
  - On the five standard face benchmarks it matches AdaFace's published IResNet-18 trained on
    the same data: 93.09% on average against 92.82%.
  - TAR is 72.9% at FAR 1e-3 but 1.8% at FAR 1e-5.
  - The 450 highest-scoring impostor pairs involve just 40 photos. The unsure rule flags all 40,
    and in every one of the 450 pairs both photos are flagged. Their cosines run from 0.81 to
    0.98, while the median genuine pair scores 0.47. The threshold has to sit at 0.809 to keep
    them out, and only 1.8% of genuine pairs reach it.
  - Rejecting the flagged photos lifts TAR at FAR 1e-5 to 51.0% (unsure rule), and cohort
    normalisation lifts it to 53.2%.
  - Photos of different people average a cosine of 0.001 when clean and 0.673 when ruined: UI
    tightness is +0.672.
  - So ArcFace from scratch forms the cluster, and this combination isn't a blind prediction.
  - Its val TAR at FAR 1e-5 swung between 0.1% and 24.4% from one epoch to the next.

## Fixed before the first run

### Training

- **IResNet-18:** the 18-layer residual network used by InsightFace and AdaFace for faces,
  trained here from random weights with AdaFace's recipe (`configs/train/default.yaml`).
  AdaFace (Kim et al., CVPR 2022) published code and settings for training it on
  CASIA-WebFace. I use their settings with the ArcFace or softmax head in place of theirs:
  - SGD with momentum 0.9 at lr 0.1, for 512 photos a step.
  - Weight decay 5e-4 on every parameter but BatchNorm's.
  - 26 epochs, with the rate cut 10x at epochs 12, 20 and 24.
  - One change from AdaFace: one epoch of warmup, as ArcFace collapsed without it in my M3 lab.
  - bf16.
- **DINOv2 ViT-S/14:** Meta's small vision transformer, pretrained without labels on 142
  million images, then fine-tuned on faces with i_use_arc_btw's settings:
  - AdamW at lr 1e-4 for the pretrained backbone and 1e-3 for the new layers (a Linear and
    BatchNorm neck, and the head), with weight decay 0.05.
  - 256 photos a step for 10 epochs. The rate warms up over the first 10% of steps, then falls
    linearly to 0.
  - bf16.
  - 112 × 112 input, as 8 × 8 patches of 14 pixels, scaled with ImageNet's mean and spread, and
    a 384-number embedding.
- **The same for all twelve runs:**
  - the data: CASIA-WebFace, 490,592 photos of 10,572 people;
  - the split by person: 9,072 training, 500 val and 1,000 test people (`splits/casia.csv`), so
    val and test people are never seen in training;
  - horizontal flips as the only augmentation;
  - the head settings;
  - up to 20 photos per person when scoring. A person with n photos gives n(n - 1) / 2 genuine
    pairs, so without a cap the few people with hundreds of photos would decide TAR;
  - the unsure rule's recipe and the ways photos are ruined;
  - the cohort.
- **Which checkpoint I score:** the last epoch's, for every run, never the best epoch on val.
  M4's TAR at FAR 1e-5 swung so much between epochs that picking the best would mostly pick luck.
- **Scoring code:** every model is scored by this repo's `evaluate.py`, DINOv2's included.

### How models are scored

- TAR at FAR 1e-3, 1e-4 and 1e-5 on the 1,000 test people, with up to 20 photos each.
  Thresholds are chosen on the 500 val people and applied to test, as a deployed system sets its
  threshold before it meets the people it will see.
- 95% intervals come from 1,000 resamples of the test people. Resampling people, not pairs,
  keeps each person's pairs together: one person with unusual photos moves all of them at once.
- LFW, CFP-FP, AgeDB-30, CALFW and CPLFW, five standard face benchmarks, scored with the
  standard 10-fold accuracy, only as a check against published numbers.
- Every setting is chosen on val. I open test once, in M6, after all twelve runs.

### Cluster metrics

For every model:

- **UI tightness:** how much closer ruining photos pulls different people together. I take the
  scored photos, compute the mean cosine over every pair of different people, then do the same
  with every photo ruined. UI tightness is the ruined mean minus the clean mean. M4's, on val's
  9,492 scored photos, is +0.672: 0.673 ruined against 0.001 clean.
  - A ruined photo is shrunk to 8 × 8 pixels and back, blurred with sigma 6, or half covered by
    a grey square, one of the three at random.
  - Being a difference, it compares fairly across models whose cosines run on different scales.
- **UI share:** whether unreadable photos are what set the FAR 1e-5 threshold. Of the impostor
  pairs at or above that threshold, it is the share containing a photo the unsure rule flags.
  M4's is 100%: all 450 top pairs, as described under What I already know.
  - It uses the photos as they are. UI tightness uses photos I ruined on purpose.
- **Fix lift:** the TAR gained at FAR 1e-5 by the unsure rule, and separately by cohort
  normalisation. If unreadable photos aren't what sets the threshold, removing or discounting
  them changes little, so no lift means there is nothing to fix.
- **Culprit overlap:** a model's culprit photos are the photos in its 450 highest-scoring val
  impostor pairs: the ones that set its FAR 1e-5 threshold. Culprit overlap is how many of a
  model's culprit photos are also culprits for the DINOv2 ArcFace seed 0 retrain. A large
  overlap means different models are fooled by the same photos, so the photos are the problem; a
  small one means each model has its own.
- **Emergence (IResNet-18 only):** when during training the cluster forms. I measure UI
  tightness after every epoch on the same 2,000 val photos. Deng et al. saw it form early. M4's
  was 0.331 after epoch 1, highest at 0.882 after epoch 9, and 0.675 at the end.

### When a difference counts

Each comparison is between two combinations, say IResNet-18 with softmax against IResNet-18 with
ArcFace, with three seeds each. Pairing every seed of one with every seed of the other makes 9
differences. I report their mean, with the smallest and the largest. The difference counts only
if:

1. all 9 differences have the same sign, and
2. it is bigger than the largest gap between two seeds of either combination, which is how far
   chance alone moved that combination.

### What counts as clustering

A group of photos of different people that sit close together in embedding space, so that their
impostor pairs score high. I don't draw a fixed line on any one metric: the cluster metrics
measure that group from different sides, and I read them together.

### What the result means

For the IResNet-18 runs:

| Result | What it means | Next experiment |
|---|---|---|
| ArcFace clusters, softmax doesn't | The loss drives it, and DINOv2 isn't the source | Test a fix during training (AdaFace's head) against the two fixes applied after training |
| Both cluster | DINOv2's pretraining is what kept softmax clear | Fine-tune a ViT-S pretrained on labelled ImageNet, to separate pretraining from architecture |
| Neither clusters | The DINOv2 fine-tune caused it, or CASIA-WebFace is too small to form it | Freeze more of DINOv2, or train from scratch on a larger dataset |

M4's seed 0 already makes the last row unlikely.

## My predictions

I wrote these on 2026-11-27, after M4's run (IResNet-18, ArcFace, seed 0) and before any other
M5 run.

**Which row of "What the result means" I expect:** ArcFace clusters and softmax doesn't, so the
loss drives the cluster and DINOv2 isn't the source. In i_use_arc_btw only the ArcFace model
formed the cluster, and I expect IResNet-18 to repeat that.

| | UI tightness | UI share | Fix lift at FAR 1e-5 |
|---|---|---|---|
| DINOv2, softmax | low, as in i_use_arc_btw | low, near 2% | unsure rule about 0; cohort normalisation small and positive |
| DINOv2, ArcFace | high, as in i_use_arc_btw | high | large for both fixes, as in i_use_arc_btw |
| IResNet-18, softmax | low | low, near 2% | unsure rule about 0; cohort normalisation small and positive |
| IResNet-18, ArcFace | high, like M4's +0.672 | high, like M4's 100% | large for both fixes, like M4's 49 and 51 points |

- **What a low UI share means:** the unsure rule always flags 1% of photos, cluster or not. If
  the flagged photos had nothing to do with the top impostor pairs, about 2% of those pairs would
  still contain one (1 − 0.99² ≈ 2%). So without a cluster I expect UI share near 2%, not 0%.
- **The unsure rule without a cluster:** it removes photos that aren't what sets the
  threshold, so it gains nothing. It could even lose a little, because it also rejects genuine
  pairs that contain a flagged photo.
- **Cohort normalisation without a cluster:** it can still help a little. It adjusts each
  photo's scores by how readily that photo matches strangers, which puts every photo's scores on
  the same scale, cluster or not. That is why speaker verification uses it in general.
  i_use_arc_btw's softmax moved by under 3 points with it.
- **I'm wrong if** IResNet-18 with softmax clusters: a UI share well above 2%, and a clear lift
  from the unsure rule. That would put the result in the "Both cluster" row.
- **Culprit overlap:** some, but not all. A photo with no recognisable features at all should
  land in the cluster of every model that forms one, so the ArcFace models should share those
  culprits. Other culprits may have real features in common that associate them in some way,
  such as the same lighting or pose, and those may differ from model to model. Softmax forms no
  cluster, so its culprits should be mostly of that second kind, and overlap less with the
  reference.
- **Emergence:** early for ArcFace, within the first epochs. Deng et al. saw it form early, and
  M4's UI tightness was already 0.331 after its first epoch. The push away from every identity
  can happen from the start: every photo begins at about 90° from its identity, past 75.7°, and
  an unreadable photo never gets closer. For softmax, which has no such push, I expect UI
  tightness to stay low throughout.

**Why ArcFace clusters and softmax doesn't:**

- **A hard-to-read photo can't get close to its own identity.** In a photo that is blurred,
  side-on or covered, the model can't tell who it is. So the photo stays at about 90° from every
  identity's row in the head, its own included.
- **ArcFace's margin then pays for pushing it away from everyone.** The loss for a photo of
  identity y is −z_y + log Σ_j e^{z_j}, where z_j is its score for identity j. It falls if z_y
  rises or the other scores fall. ArcFace scores the photo's own identity at s·cos(θ + m) and the
  others at s·cos(θ). Moving the photo away from every identity lowers its own score at rate
  sin(θ + m) and the others' at rate sin(θ). Past θ = (180° − 28.6°) / 2 = 75.7°, the others fall
  faster, so the gap widens and the loss falls without the model learning who is in the photo.
  This is the collapse from my M3 lab (L2), confined to the photos the model can't read.
- **Away from everyone is the same place for every unreadable photo.** The push points away from
  the identities the photo scores highest, so it depends only on where the identity rows sit,
  not on whose photo it is. The image carries no information about who it shows, so every
  unreadable photo is pushed the same way, towards the place where even its best score with any
  identity is as low as possible: a gap between the identities. The network is also one function:
  what remains in these photos is mostly the same ("blurred", "half grey", "tiny"), and nothing in
  the loss rewards keeping them apart. So they group.
- **Softmax has no margin.** With m = 0 the threshold is (180° − 0) / 2 = 90°, so a photo at
  about 90° gets no push either way. Softmax also keeps the embedding's length, as a logit is
  |W_j| |x| cos(θ_j), so it can say "unsure" with a short embedding. Comparing photos by cosine
  throws the length away, and a short embedding can point anywhere, so nothing groups.

**What M4 already shows.** I took the 9,072 ruined training photos (one per training person)
and the same photos clean, and measured their angles to the trained head's identity rows:

| | Clean | Ruined |
|---|---|---|
| Angle to own identity (median) | 39.1° | 89.1° (10% to 90%: 79° to 92°) |
| Angle to nearest other identity (median) | 68.6° | 82.5° |
| Further than 151.4° from own identity | 0% | 0% |
| Mean cosine between photos of different people | 0.001 | 0.670 |

- Ruined photos sit at about 90° from their own identity, past 75.7°, and further from their
  nearest other identity than clean photos are. The model has put them where they avoid every
  identity, and photos of different people there average a cosine of 0.670.
- None gets past 151.4°, where ArcFace switches to its fallback, cos θ − m·sin m. So the fallback
  plays no part.
- These are photos I ruined on purpose, standing in for val's naturally unreadable ones, from
  one model. They fit the explanation without proving it. The softmax runs give the comparison.

**How far apart I expect seeds of the same combination to land:** close together, though I don't
know. i_use_arc_btw trained one run per head, so it never measured the effect of a seed. One
warning sign: M4's val TAR at FAR 1e-5 swung between 0.1% and 24.4% from one epoch to the next,
so TAR at FAR 1e-5 may differ between seeds far more than the cluster metrics do.

## Changes

Each entry gives the date, what changed and why.

- **2026-11-29: culprit overlap now counts pairs, not photos.** I changed it after seeing every
  M5 result on val, and before looking at test.
  - **Before:** how many of a model's culprit photos are also culprits of the DINOv2 ArcFace
    seed 0 retrain (the reference). Culprit photos are the photos in a model's 450
    highest-scoring val impostor pairs.
  - **What was wrong with a count of photos:**
    - Those 450 pairs are made of 40 to 46 photos for IResNet-18 ArcFace, where a few photos
      are in dozens of pairs each, and of about 620 for softmax, where most photos are in a
      single pair.
    - A model with 620 photos hits the reference's 64 by chance far more often: about 4 photos,
      against 0.3 for 43 photos. So softmax's 20 and IResNet-18 ArcFace's 17 looked alike,
      though the first is about 5 times chance and the second about 60 times.
    - The reference was also compared with itself and scored 64 of 64.
  - **Now:** the share of a model's 450 top impostor pairs that include one of the reference's
    culprit photos, so a photo counts once for every pair it is in, as with UI share. Pairs
    drawn at random would give about 1.3%.
  - **The reference run gets no culprit overlap.** So DINOv2 ArcFace has two seeds for this
    measure, and no difference in culprit overlap involving it can count.
