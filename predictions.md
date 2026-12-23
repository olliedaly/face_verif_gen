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

# M7

## Aim

Test whether adding generated photos to training fixes a specific weakness of a face model.

## Data

- CASIA-WebFace, split by person: 9,072 people for training, 500 for val and 1,000 for test. Val
  is used for every choice. Test is used once, at the end.
- Val's 500 people have 23,062 photos.
- **Scored photos:** up to 20 per person, picked at random with a fixed seed (`face_seed: 0`), as
  in M4 to M6, so that people with hundreds of photos don't dominate. 358 people give 20; the
  other 142 have fewer and give all of theirs. Total: 9,492.
- **Same-person pairs:** every pair of scored photos of one person: 86,292. A person with 20
  photos gives 190.
- **Different-person pairs:** every pair of scored photos of two different people: 44,957,994.

## Plan

1. Find the kind of same-person pair the model wrongly rejects most often on val.
2. Generate training photos of that kind. Turned heads come from Arc2Face, an image generator
   that draws new photos of a person from their existing photos. Blurred, darkened or brightened
   photos come from code applied to real training photos.
3. Check that each generated photo shows the intended change and still shows the same person.
4. Retrain twice: once with these photos added, and once with the same number of generated
   photos not of that kind. A fix that appears only in the first run comes from the kind of
   photo, not the number.
5. Measure both retrained models on test, once.

## Scoring

- The model maps each photo to an embedding of 512 numbers. The cosine of two embeddings
  measures how alike they are, from −1 to 1.
- **Cohort normalisation** (from M6): each photo is compared with 18,144 training photos of
  other people, 2 per training person. A pair's score is how many standard deviations the
  cosine of its two embeddings lies above each photo's typical cosine with those people,
  averaged over the two photos. A photo that resembles everyone gets lower scores.
- **Threshold:** set on val so that 1 in 10,000 different-person pairs scores above it (FAR
  1e-4). Pairs above it are accepted as the same person.
- **FNMR:** the share of same-person pairs scoring below the threshold, i.e. wrongly rejected.
- **Unreadable photos:** photos too blurred, dark or covered for the model to identify. M6 found
  that they match many people and cause most of the highest-scoring different-person pairs.
- **Unsure flag** (from M6): 9,072 training photos, one per training person, were ruined
  (shrunk to 8 × 8 pixels, heavily blurred, or half covered by a grey square). The average of
  their embeddings is the model's "can't tell who this is" direction. The 1% of val photos
  closest to it are flagged as unreadable.

## Model

IResNet-18 trained with ArcFace on the training split: three copies, trained in M4 and M5 with
seeds 0, 1 and 2. The seed sets the starting weights, the order of photos and which photos are
mirrored. ArcFace is a loss that requires each photo to be closer to its own person than to any
other, by a fixed angle.

- **Why this model:** M5 trained four models: IResNet-18 or DINOv2 (a network pretrained on
  general images), each with ArcFace or softmax loss. With cohort normalisation, this one did
  best on test: it accepted 54.7% of same-person pairs at a threshold passing 1 in 100,000
  different-person pairs. It was trained only on CASIA-WebFace, so pretraining on other data
  cannot explain a weakness or a fix.
- **Why cohort normalisation:** without it, unreadable photos set the threshold and the three
  copies disagree. FNMR on val ranges from 45.9% to 50.7% across copies without it, and from
  35.7% to 35.9% with it. Agreement within 0.2 points lets a gain of a few points be told apart
  from differences between training runs.

The model's FNMR on val is therefore about 36%.

## Tags

Measured by `tags.py` on all 23,062 val photos, without a face model, so that grouping pairs by
them does not depend on the model being tested, and each can be produced in generated photos.

- **Yaw:** how far the head is turned left or right, in degrees; 0 faces the camera. From
  6DRepNet, a published head-pose estimator. CFP-FP is a benchmark of 7,000 pairs, each a
  frontal and a profile photo of one person. On it, 6DRepNet reads frontal photos at a median of
  2.7° and profiles, truly about 90°, at 61°. It reads the profile as more turned in all 7,000
  pairs. It ranks photos correctly but underestimates large turns.
- **Sharpness:** the variance over the face of the Laplacian, a filter that is 0 where
  brightness is constant or changes linearly, and large at abrupt changes such as the outline of
  an eye. Blur lowers it. Only its ranking is used.
- **Brightness:** the mean grey level over the face, from 0 (black) to 255 (white).

"The face" is rows 36 to 99 and columns 28 to 83 of the 112 × 112 aligned photo, which contain
the eyes, nose and mouth.

## Slices

FNMR over all same-person pairs measures how often the model fails, not on which pairs. Grouping
the pairs by a tag and computing FNMR per group shows which property raises the failure rate,
and so which photos to generate. Each group is a slice.

Only same-person pairs are sliced. The target is failure to recognise one person across a change
of head turn, sharpness or light, which is a wrong rejection. At this threshold there are about
31,000 wrong rejections (36% of 86,292) and about 4,500 wrong acceptances (1 in 10,000 of
44,957,994).

Four groupings each give a pair one number from its two photos:

1. **Turn difference:** the difference between the two photos' yaws, ignoring left or right.
   - The model was trained with random mirroring, and treats a photo and its mirror image as
     nearly identical. Their median cosine is 0.91, against 0.47 for two photos of one person
     (seed 0, the 9,492 scored photos).
   - Counting direction would add 9,275 pairs, turned in opposite directions by amounts less
     than 40° apart, to the 40°-and-over slice, which holds 8,467.
   - Cut-offs: 10°, 20°, 30° and 40°. With 40°, the most extreme turn slice holds 9.8% of pairs,
     close to the most extreme slice of each other grouping (9.3% to 9.5%). A smaller, more
     extreme slice would have a larger rise for that reason alone.
2. **Sharpness of the blurrier photo,** since a pair is limited by its worse photo.
   - Cut-offs: the sharpness values below which 5%, 10%, 25% and 50% of the scored photos fall.
   - A pair is in the blurriest slice if either photo is among the blurriest 5%, so that slice
     holds about 10% of pairs.
3. **Brightness of the darker photo.** Cut-offs: the darkest 5%, 10% and 25% of scored photos.
4. **Brightness of the brighter photo.** Cut-offs: the brightest 5%, 10% and 25% of scored
   photos.

| Slice | Same-person pairs | People |
|---|---|---|
| **Turn difference** | | |
| under 10° | 40,200 | 500 |
| 10° to 20° | 20,252 | 500 |
| 20° to 30° | 11,263 | 483 |
| 30° to 40° | 6,110 | 436 |
| 40° and over | 8,467 | 366 |
| **Blurrier photo** | | |
| blurriest 5% (sharpness under 41.8) | 8,225 | 268 |
| 5% to 10% (41.8 to 64.0) | 7,815 | 267 |
| 10% to 25% (64.0 to 140.4) | 20,490 | 441 |
| 25% to 50% (140.4 to 350.6) | 26,089 | 492 |
| both in the sharper half (350.6 and over) | 23,673 | 497 |
| **Darker photo** | | |
| darkest 5% (grey level under 68.2) | 8,021 | 225 |
| 5% to 10% (68.2 to 81.9) | 7,334 | 258 |
| 10% to 25% (81.9 to 106.6) | 19,623 | 436 |
| neither in the darkest 25% (106.6 and over) | 51,314 | 498 |
| **Brighter photo** | | |
| brightest 5% (grey level over 184.6) | 8,016 | 213 |
| 5% to 10% (174.4 to 184.6) | 7,353 | 266 |
| 10% to 25% (156.7 to 174.4) | 20,185 | 422 |
| neither in the brightest 25% (156.7 and under) | 50,738 | 500 |

Each grouping covers all 86,292 pairs once. There are 18 slices.

## Minimum size

A slice is used only if it has at least 600 pairs from at least 50 people.

- With 600 pairs, the 95% Wilson interval (a standard confidence interval for a proportion) of
  an FNMR is at most ±4 points.
- With at least 50 people, a few people's photos cannot determine a slice.
- All 18 slices qualify. The smallest is turn difference 30° to 40°, with 6,110 pairs. The
  fewest people, 213, are in the brightest 5%.

## Rule

1. **Rise:** for each slice and each seed, the slice's FNMR minus the FNMR over all 86,292
   pairs.
2. **The weakness** is the slice with the largest rise averaged over the three seeds, provided
   its rise is positive for every seed.
3. **95% interval of its rise:** resample the 500 val people with replacement 1,000 times,
   recompute the rise each time, and take the middle 95%. People are resampled rather than pairs
   because pairs that share a person are correlated.
4. **Unsure check:** recompute the rise without pairs that contain a flagged photo. If the rise
   falls by more than half, the slice is mainly unreadable photos, which added training photos
   cannot fix. The weakness is then the slice with the next largest rise.

## Fixed in advance

Among 18 slices, some will have a high FNMR by chance. Choosing slices or the rule after seeing
their FNMRs would favour those slices, and their excess would shrink on retesting whether or not
anything was fixed. The slices and the rule were therefore fixed before any slice's FNMR was
computed. Only the tags and the slice sizes, which do not use the model, had been examined.
Changes after that point are recorded under [Changes to M7](#changes-to-m7).

## Outside checks

Not used to choose the weakness. After retraining, accuracy (the share of pairs judged
correctly) on CFP-FP and CPLFW, whose pairs differ in head turn, and on CALFW and AgeDB-30,
whose pairs differ in age. They test whether a fix holds beyond CASIA-WebFace.

## Result on val

`slices.py`, written to `outputs/m7/slices_val.md`.

- **The weakness: turn difference 40° and over.** FNMR 68.8%, 69.2% and 68.5% for seeds 0, 1
  and 2, against 35.7%, 35.9% and 35.9% over all same-person pairs. Mean rise: +33.0 points,
  95% interval +30.7 to +35.4.
- **Unsure check:** without pairs containing a flagged photo the rise is +32.3 points, so
  unreadable photos explain almost none of it.
- **FNMR rises steadily with turn difference:** 26% under 10°, 33% at 10° to 20°, 41% at 20° to
  30°, 51% at 30° to 40°, 69% at 40° and over.
- **Next largest rises:** the blurriest 5% of photos, +26.9 points (+24.3 without flagged pairs),
  and the darkest 5%, +16.6. The brightest photos are matched better than average: every
  brighter-photo slice above the 75% cut-off has a negative rise.
- Every pair in the weakness that all three seeds reject, 4,980 pairs, is listed by path in
  `outputs/m7/weakness_failures_val.csv`.

## Generated photos

- **Generator:** Vec2Face+ (Wu et al., 2025), built to make face-recognition training sets. It
  draws a 112 × 112 photo, in the same alignment as CASIA-WebFace's, from a person's identity
  code (from its own face model, ArcFace R100 trained on Glint360K) and a drawing of five
  landmarks that sets the head's pose. Its generator was trained on WebFace4M.
- **Trial, on 20 val people the model never trained on,** 5 front-facing photos each, scored by
  seed 0 with cohort normalisation at FAR 1e-4. Each generated photo is compared with the
  person's other front-facing photos:

  | Photos compared with real front-facing ones | Yaw | Accepted as the same person |
  |---|---|---|
  | Real front-facing | | 70% |
  | Real, turned 40° or more | median 58° | 34% |
  | Generated, front-facing landmarks | median 4° | 74% |
  | Generated, most-turned landmarks | median 70° to 75° | 41% to 47% |

  Generated photos compared with other people's photos were accepted 0.03% to 0.13% of the
  time, against the 0.01% the threshold allows: they resemble strangers a little more than real
  photos do.
- **Arms:** each adds 89,680 photos to the 422,091 training photos, 10 for each of 8,693 people
  and fewer for 379, the same per person in every arm.
  - **turned-generated:** Vec2Face+ photos from each person's 10 least-turned photos, with
    turned landmarks. Kept if 6DRepNet reads at least 35° (84% of candidates) and Vec2Face+'s
    face model gives a cosine of at least 0.5 with the reference (99.8%). Median yaw 67°.
  - **ordinary-generated:** from the same references, with front-facing or slightly turned
    landmarks; kept if under 25° (87%). Median yaw 7°. It measures what generated photos add
    when they aren't turned, including what Vec2Face+'s much larger training data brings.
  - **turned-real:** real training photos turned at least 40°, repeated. Median yaw 55°. It
    measures what showing the existing turned photos more often achieves without generating any.
    47,287 of the training photos (11%) are turned that far; they belong to 7,370 people. Each
    person's places are filled from their own turned photos, drawn at random with repeats. The
    1,702 people with none get photos drawn from everyone's turned photos instead, each keeping
    its own person's label. 32,871 different photos fill the 89,680 places: each is added 2.7
    times on average and at most 13 times, on top of its one copy already in training.
- **Retraining:** each arm with seeds 0, 1 and 2, otherwise as M4 and M5 trained. Compared on
  val with the M4 and M5 runs, which added nothing: FNMR in the turn difference 40° and over
  slice, and over all same-person pairs, at each run's own FAR 1e-4 threshold.

## Result of retraining, on val

`arms.py`, written to `outputs/m7/arms/arms_val.md`. Each run's same-person pairs are scored
at its own val threshold. An arm's **change** is the mean FNMR of its three runs minus the mean
of the three M4 and M5 runs (the baseline), in points; its 95% interval comes from 1,000
resamples of val's 500 people, the same resamples for every arm.

| FNMR, mean of 3 runs | Baseline | turned-generated | ordinary-generated | turned-real |
|---|---|---|---|---|
| All same-person pairs (86,292) | 35.8% | 35.2% | 35.3% | 38.8% |
| Turn difference 40° and over (8,467) | 68.8% | 66.4% | 69.1% | 72.7% |

| Change from baseline, points | turned-generated | ordinary-generated | turned-real |
|---|---|---|---|
| All same-person pairs | −0.6 (−0.8 to −0.4) | −0.5 (−0.8 to −0.3) | +3.0 (+2.7 to +3.3) |
| Turn difference under 10° | −0.1 (−0.3 to +0.1) | −0.7 (−0.9 to −0.4) | +2.5 (+2.2 to +2.8) |
| 10° to 20° | −0.5 (−0.8 to −0.2) | −0.8 (−1.1 to −0.5) | +3.1 (+2.7 to +3.5) |
| 20° to 30° | −0.6 (−1.1 to −0.2) | −0.3 (−0.8 to +0.1) | +3.5 (+3.0 to +4.0) |
| 30° to 40° | −1.7 (−2.3 to −1.1) | −0.2 (−0.9 to +0.5) | +3.8 (+3.1 to +4.6) |
| 40° and over | −2.4 (−3.3 to −1.6) | +0.3 (−0.5 to +1.0) | +3.8 (+3.0 to +4.7) |

In every row, the three runs of a group lie within 1.1 points of each other.

## Result on test

`scripts/m7_test.sh`, run once, written to `outputs/m7/arms/arms_test.md`. Test's 1,000 people
give 18,814 scored photos and 169,946 same-person pairs. Thresholds are val's, as above.

| FNMR, mean of 3 runs | Baseline | turned-generated | ordinary-generated | turned-real |
|---|---|---|---|---|
| All same-person pairs (169,946) | 34.5% | 33.8% | 33.7% | 37.3% |
| Turn difference 40° and over (16,673) | 69.4% | 66.5% | 69.3% | 72.8% |

| Change from baseline, points | turned-generated | ordinary-generated | turned-real |
|---|---|---|---|
| All same-person pairs | −0.7 (−0.9 to −0.5) | −0.7 (−0.9 to −0.6) | +2.8 (+2.6 to +3.0) |
| Turn difference under 10° | −0.3 (−0.4 to −0.1) | −0.7 (−0.9 to −0.5) | +2.3 (+2.1 to +2.5) |
| 10° to 20° | −0.5 (−0.7 to −0.2) | −1.0 (−1.2 to −0.7) | +2.9 (+2.7 to +3.2) |
| 20° to 30° | −0.7 (−1.0 to −0.4) | −0.9 (−1.2 to −0.6) | +3.6 (+3.2 to +4.0) |
| 30° to 40° | −1.3 (−1.8 to −0.7) | −0.8 (−1.3 to −0.4) | +3.8 (+3.3 to +4.3) |
| 40° and over | −2.8 (−3.5 to −2.2) | −0.1 (−0.6 to +0.4) | +3.5 (+2.8 to +4.1) |

Outside checks: accuracy, mean of 3 runs, with the lowest and highest run in brackets.

| Accuracy | Baseline | turned-generated | ordinary-generated | turned-real |
|---|---|---|---|---|
| CPLFW (head turn) | 85.6% [85.5, 85.8] | 86.2% [86.0, 86.4] | 85.7% [85.4, 85.9] | 85.4% [85.0, 85.6] |
| CFP-FP (head turn) | 95.0% [94.8, 95.1] | 95.2% [95.0, 95.3] | 94.7% [94.2, 95.3] | 94.6% [94.1, 95.2] |
| CALFW (age) | 92.9% [92.8, 93.0] | 92.8% [92.5, 93.0] | 93.0% [92.9, 93.1] | 92.0% [91.9, 92.1] |
| AgeDB-30 (age) | 92.7% [92.6, 92.8] | 93.0% [92.5, 93.3] | 93.5% [93.2, 93.6] | 92.3% [92.2, 92.5] |

## Findings

- **Turned generated photos reduce the weakness.** On test, FNMR for turn differences of 40° and
  over falls from 69.4% to 66.5%, a change of −2.8 points (95% interval −3.5 to −2.2). Val gave
  −2.4. The change grows with turn difference, from −0.3 under 10° to −2.8 at 40° and over. On
  CPLFW every turned-generated run scores above every baseline run.
- **The turn causes the change at 40° and over.** ordinary-generated adds the same number of
  generated photos of the same people from the same references, and changes FNMR there by −0.1
  (−0.6 to +0.4). It lowers FNMR for small turn differences instead (−0.7 under 10°), and over
  all pairs both generated arms give the same −0.7. Between 30° and 40° on test, both arms help
  (−1.3 and −0.8), so the separation is clear only at 40° and over.
- **The fix is partial.** On test the weakness's FNMR exceeds the FNMR of all same-person pairs
  by 34.9 points in the baseline and by 32.7 points with turned-generated.
- **Repeating real turned photos makes the model worse at every turn difference**, by 2.3 to 3.8
  points on test, and on both age benchmarks. Each repeated photo is seen about 3.7 times an
  epoch on average, so the model may fit those photos rather than turned faces in general. This
  was not tested.
- Yaw is 6DRepNet's reading, which underestimates large turns ([Tags](#tags)): a profile, truly
  about 90°, reads as about 61°. About 1% of its readings are wrong
  ([Mirror check](#mirror-check-after-test)).

## Mirror check, after test

Made on 2026-12-09, after a random sample of val photos showed one read as yaw −1°, pitch −25°,
roll +30°. Aligned photos have level eyes, so roll should be near 0.

Each val photo was mirrored left to right and read again. A correct reading of the mirror has the
same pitch and the opposite yaw and roll. The **mirror error** is |yaw of the mirror + yaw of the
original|. Over all 23,062 val photos its median is 0.7° and its 99th percentile 9.6°; the photo
above has 55.7°.

88 of the 9,492 scored photos have a mirror error above 10°. They are in 1,563 of the 86,292
same-person pairs (1.8%) and in 501 of the 8,467 pairs whose turns differ by 40° or more (5.9%).

| FNMR on val, mean of 3 runs | Baseline | turned-generated | ordinary-generated | turned-real |
|---|---|---|---|---|
| All same-person pairs (86,292) | 35.8% | 35.2% | 35.3% | 38.8% |
| All, without those pairs (84,729) | 34.9% | 34.3% | 34.3% | 37.9% |
| Turn difference 40° and over (8,467) | 68.8% | 66.4% | 69.1% | 72.7% |
| 40° and over, without those pairs (7,966) | 67.3% | 64.7% | 67.5% | 71.2% |

| Change from baseline at 40° and over, points | turned-generated | ordinary-generated | turned-real |
|---|---|---|---|
| All pairs | −2.4 | +0.3 | +3.8 |
| Without those pairs | −2.6 | +0.3 | +3.9 |

Leaving those pairs out lowers every group's FNMR by about 1 point over all pairs and by 1.5 to 1.7
points at 40° and over. Each arm's change at 40° and over moves by 0.14 points or less, and the gap
between the 40°-and-over pairs and all pairs in the baseline goes from 33.0 to 32.4 points. The
check was made on val only; test was not scored again.

## Changes to M7

- **2026-12-06, before any slice's FNMR was computed:**
  - Turn cut-offs changed from 10°, 20°, 30°, 45° and 60° to 10°, 20°, 30° and 40°. Once left
    and right were counted alike, the 60°-and-over slice held 3.0% of pairs against about 9.5%
    for the other groupings' most extreme slices, which would have favoured pose.
  - Predictions dropped.
- **2026-12-06, before any training photo was generated:**
  - Generator changed from Arc2Face to Vec2Face+. Vec2Face+ is newer, was built to make
    face-recognition training sets, and sets pose from a landmark drawing, without the 3D face
    model Arc2Face needs.
  - A third arm, turned-real, was added, and each arm is trained with 3 seeds rather than once.
- **2026-12-08, after the val results and before test was opened:** the comparison was given
  95% intervals over resampled people (`arms.py`). Test was then run once with it unchanged.

# BFW

Written on 2026-12-23, before any model here was scored on BFW. The code is `bfw.py`.

## Aim

Measure whether the twelve M5 models make more errors on some demographic groups than on others, as
trained and with each fix.

## Data

- BFW ([datasheet](docs/casia_datasheet.md#bfw)): 25 photos of each of 800 people, 100 people in
  each of eight groups. The groups are Asian, Black, Indian and White women and men, as its authors
  name them.
- Photos are aligned with the authors' landmarks, as the training photos were. The 329 photos in
  which their detector found no face are left out.
- **People also in CASIA are left out.** The models were trained on some of them, so they would make
  fewer errors there. InsightFace's public model, which was trained on other photos, finds 45: their
  mean embedding in BFW has a cosine of 0.69 or more with a CASIA person's. For everyone else it is
  0.53 or less. That leaves 85 to 100 people in each group.
- **Doubtful photos:** 563 of the 18,559 photos left are closer, by the same public model, to another
  BFW person's mean embedding than to their own person's. Some are filed under the wrong name, and
  others are only hard to recognise. They are 0.9% of White men's photos and 4.9% of Asian women's,
  so wrong names alone could look like a difference between groups. The rates reported are without
  them, and a difference has to show with them too.
- Every pair of photos within a group is scored. Without the doubtful photos, that is 24,000 to 27,400
  same-person pairs and 2.1 to 2.8 million different-person pairs in each group. Pairs of people from
  two groups aren't scored.

## Scoring

- **Threshold:** each run keeps the thresholds set on val, at FAR 1e-3 and 1e-4, and uses the same
  ones for all eight groups. Nothing is chosen on BFW. FAR 1e-5 isn't used, because at that rate a
  group would have only 20 to 30 false accepts.
- **FAR**, the share of a group's different-person pairs accepted, is compared as a ratio: the
  group's FAR divided by White men's.
- **FNMR**, the share of a group's same-person pairs rejected, is compared as a difference in
  percentage points: the group's FNMR minus White men's.
- White men are the reference because most of the training photos are of White people: 84.5%, against
  11.3% African, 2.6% Asian and 1.6% Indian, by the
  [RFW authors' estimate](https://arxiv.org/abs/1812.00194).
- Both comparisons use the mean of a combination's three runs. Their 95% intervals come from 1,000
  resamples of each group's people, the same resamples for every run.

## Rule

- A difference counts if its 95% interval excludes no difference (a ratio of 1, or 0 points) and all
  three runs agree on its direction, both without the doubtful photos and with them.
- FARs are compared only if both groups average at least 30 false accepts a run.
- The main comparisons are at FAR 1e-4, as trained and with cohort normalisation. FAR 1e-3 and the
  unsure rule are reported beside them.
- **Unreadable photos:** as trained, the ArcFace models accept many pairs of them. On val at FAR
  1e-4, 86% of the different-person pairs that IResNet-18 ArcFace accepts contain a photo the unsure
  rule flags, and 13% of DINOv2 ArcFace's. A group with more of these photos has a higher FAR,
  whoever is in it. So a FAR difference is put down to the groups' faces only if it also counts under
  the unsure rule, which rejects every such pair.
- **What chance alone does:** BFW's 755 people were shuffled into eight random groups of the same
  sizes 210 times, so no group should differ. A difference still counted in 2.7% to 5.0% of the FAR
  comparisons and 2.5% to 4.2% of the FNMR comparisons, depending on the model. There are 56 main
  comparisons of each kind, so about two of each would count by chance. They come together, because
  all seven groups are compared with the same 95 White men: no main FAR comparison counted in 60% of
  the shuffles, and nine or more did in 5%. FNMR was much the same.
- **What it would miss:** in the shuffles, the 95% interval typically reached a factor of 1.6 to 1.9
  either way for FAR at 1e-3, a factor of 1.9 to 3.1 at 1e-4, and 4 to 6 points either way for FNMR.
  So a difference that doesn't count isn't evidence that two groups have the same error rate.

## Already known

A pilot on [FairFace](https://arxiv.org/abs/1908.04913), whose photos have group labels but no
names, so it gives FAR only. It used the validation photos of adults in which a face was found with
a detection score of at least 0.5. This is IResNet-18 ArcFace's FAR at val's FAR 1e-3 threshold, the
mean of its three runs:

| Group | Women, as trained | Women, cohort normalisation | Men, as trained | Men, cohort normalisation |
|---|---|---|---|---|
| East Asian | 7.07% | 5.96% | 4.76% | 4.33% |
| Indian | 5.38% | 5.03% | 2.27% | 2.23% |
| Black | 3.36% | 3.29% | 1.60% | 1.48% |
| White | 0.65% | 0.50% | 0.55% | 0.36% |

So Asian, Black and Indian people are expected to have a higher FAR than White men on BFW too, and
Asian women the highest. The pilot says nothing about FNMR.

## What it can't show

- **What causes a difference.** The groups' shares of the training photos are one possible cause.
  Differences between the groups' photos are another: the eyes are under 20 pixels apart in 7%
  (Indian women) to 13% (Asian men) of photos, and 12% of White men's.
- **Whether a group's FAR is above the target.** Val's photos and BFW's come from different
  collections, which can change FAR on its own. Only groups within BFW are compared.
- **Hard photos among the doubtful ones.** Leaving them out lowers a group's FNMR, most where there
  are most of them. So a real FNMR difference can be missed.

## Result

`bfw.py`, run on 2026-12-23, written to `outputs/bfw/bfw.md`. [docs/groups.md](docs/groups.md) has the
tables.

- **FAR:** 48 of the 56 main comparisons count, all as higher. They are the six Asian, Black and
  Indian groups in every combination, as trained and with cohort normalisation, at 3.1 to 119 times
  White men's FAR. The same six groups count in every combination under the unsure rule too, so the
  differences are put down to the groups' faces. White women's eight don't count.
- **FNMR:** 27 of the 56 count. White women's FNMR is higher than White men's in all eight, by 8.3 to
  10.4 points. It is also higher for Asian women in six, Black women in four, Black men in three and
  Asian men in two. For Indian women it is lower in four, as trained in every combination.
- **Against the pilot:** all six groups do have a higher FAR than White men. Asian women don't have
  the highest: Indian women do in six of the eight cases.

## Change after the result

- **2026-12-23:** `bfw.py` can now also score an 8-bit model made by `edge.py`. It was run on the web
  demo's model, for the rates on the demo's page and in docs/groups.md.
- **2026-12-23, after the result was seen:** two parts were added. docs/groups.md has their results.
  - `bfw_same_far.py` gives each group a threshold of its own, so that every group has the same FAR, and
    compares their FNMRs. With one threshold, a group's FNMR also depends on how strict the threshold is
    for it, so the FNMR result above doesn't show whether a model is less accurate for a group. It uses
    the rule above, at four FARs. It also repeats the comparison on the sharper half of the photos, on
    faces that weren't enlarged, and on photos that InsightFace's public model identifies.
  - `training_groups.py` estimates each group's share of the training photos, to compare the shares with
    the error rates.
