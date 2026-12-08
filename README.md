# face_verif_gen
## Face verification trained from scratch, tested for failure modes, and improved with generated data.

A face verification model decides whether two photos show the same person. It turns each photo
into a list of numbers, its **embedding**, and accepts the pair when the cosine similarity of the
two embeddings is above a threshold. The threshold is set from pairs of photos of different
people. At a **FAR** (false accept rate) of 1e-5, it is set so that 1 pair of different people in
100,000 is accepted.

The model learns to make embeddings by classifying training photos by person. For each training
photo it gives every training person a score, and the **loss** is a number that is low when the
photo's own person scores well above everyone else. Training adjusts the model's weights to lower
the loss. This project compares two losses:

- **Softmax loss:** each person's score is the dot product of the photo's embedding with a vector
  learned for that person. The loss is the cross-entropy of these scores: minus the log of the
  probability they give the photo's own person.
- **ArcFace loss:** each person's score is 64 times the cosine between the photo's embedding and
  that person's vector. Before the cross-entropy, 0.5 radians (28.6°) is added to the angle
  between the photo and its own person's vector, which lowers that person's score. To keep the
  loss low, the model must place each photo nearer its own person than softmax loss requires.

At FAR 1e-5, a model trained with ArcFace loss can accept almost no pairs of photos of the same
person. Photos too poor to recognise anyone in, such as blurred, tiny or half-covered ones, get
very similar embeddings whoever they show. Pairs of these photos of different people then score
higher than almost any pair of photos of the same person, the threshold has to sit above them,
and almost every same-person pair falls below it. This README calls that group of embeddings the
**unreadable-face cluster**
([Deng et al., WACV 2023](https://openaccess.thecvf.com/content/WACV2023/papers/Deng_Harnessing_Unrecognizable_Faces_for_Improving_Face_Recognition_WACV_2023_paper.pdf)).

An earlier project, [i_use_arc_btw](https://github.com/olliedaly/i_use_arc_btw), found the
cluster in a model that started from DINOv2, a network pretrained on 142 million unlabelled
images, and was then trained on faces with ArcFace loss. The same model trained with softmax loss
had no cluster. The cluster could therefore come from DINOv2's pretraining or from the ArcFace
loss, and this project tests which.

It trains twelve models on CASIA-WebFace, a public dataset of about 490,000 photos of 10,572
people, and tests them on 1,000 of those people whom no model saw in training. The twelve are two
**backbones** (the network that turns a photo into an embedding: IResNet-18 trained from scratch,
and DINOv2 ViT-S/14 fine-tuned), times the two losses, times three seeds (copies trained from
different random starting points). A backbone with a loss is called a **combination**, and named
by both, such as IResNet-18 ArcFace.

Both backbones form the cluster when trained with ArcFace loss, DINOv2 more weakly and less
consistently across seeds than IResNet-18. Neither forms it when trained with softmax loss. So the
cluster comes from the ArcFace loss, not from DINOv2's pretraining.

The work was done in milestones, M1 to M7. In the last, M7, the project looks for the same-person
pairs that IResNet-18 ArcFace most often rejects, and finds them to be pairs whose head turns
differ by 40° or more. It then retrains the model with generated photos of turned heads added to
its training photos. On test, the share of those pairs the model rejects falls from 69.4% to
66.5%. Adding the same number of generated photos of heads facing the camera changes that share by
only 0.1 points ([details](#a-weakness-and-generated-photos-that-fix-part-of-it)).

## Results on test

The photos of people not used in training are split into two sets. **Val**, 500 people, was used
while developing, to choose settings and thresholds. **Test**, 1,000 people, was scored once for
these twelve models, after every setting and analysis had been fixed on val. Thresholds are chosen
on val and applied to test, as a deployed system sets its threshold before meeting its users.
**TAR** (true accept rate) is the share of same-person pairs accepted, and **FNMR** (false
non-match rate), the share of same-person pairs rejected, is 1 − TAR. Each number is the mean of
three seeds, and a range in square brackets is the lowest and highest seed.

![ROC curves on test](docs/img/roc_test.png)

The curves above (ROC curves) show each combination's TAR at every FAR, with each threshold set on
test itself. The table below uses val's thresholds instead. On test these let through slightly
more different-person pairs than their target (1.2 to 1.8 times as many at FAR 1e-5), so the
table's TARs at FAR 1e-5 are a little higher than the curves'.

| TAR at | FAR 1e-3 | FAR 1e-4 | FAR 1e-5 |
|---|---|---|---|
| IResNet-18, softmax | 70.3% | 57.5% | **45.0%** |
| IResNet-18, ArcFace | **73.9%** | 54.3% | 1.7% [0.7%, 2.2%] |
| DINOv2, softmax | 61.8% | 46.9% | 34.3% |
| DINOv2, ArcFace | 71.7% | **58.9%** | 38.3% [30.6%, 44.0%] |

At FAR 1e-3, ArcFace loss gives the higher TAR on both backbones. At FAR 1e-5, IResNet-18
ArcFace's TAR falls to 1.7%, against 45.0% for IResNet-18 softmax. DINOv2 ArcFace stays ahead of
DINOv2 softmax at FAR 1e-5 (38.3% against 34.3%), but its seeds range from 30.6% to 44.0%.

### Two fixes

Neither fix retrains the model. Both change only how a pair's cosine is turned into an accept or
reject decision, and both are built from training photos.

- **Unsure rule** (Deng et al.): 9,072 training photos, one per training person, are ruined by
  shrinking, blurring or half covering them. The average of their embeddings points in the model's
  "can't tell who this is" direction. The 1% of photos whose embeddings lie closest to that
  direction are flagged as unreadable, and any pair containing one is rejected.
- **Cohort normalisation** (AS-norm, from speaker verification): each photo is compared with
  18,144 training photos, two per training person, and the mean and standard deviation of its 300
  highest cosines are recorded. A pair's score is how many standard deviations its cosine lies
  above each photo's mean, averaged over its two photos. A photo that resembles many strangers
  therefore needs a higher cosine to be accepted.

| TAR at FAR 1e-5 | As is | Unsure rule | Cohort normalisation |
|---|---|---|---|
| IResNet-18, softmax | 45.0% | 44.4% | 46.8% |
| IResNet-18, ArcFace | 1.7% | 52.8% | **54.7%** |
| DINOv2, softmax | 34.3% | 34.2% | 35.2% |
| DINOv2, ArcFace | 38.3% | 46.9% | 48.0% |

With either fix applied, ArcFace loss gives a higher TAR than softmax loss at all three FARs on
both backbones. The highest TAR at FAR 1e-5 is IResNet-18 ArcFace's with cohort normalisation.

### The cluster in each model

Three numbers measure the cluster. The first two are named after Deng et al.'s term for it, UI,
short for unrecognisable identity.

- **UI tightness:** the mean cosine between ruined photos of different people, minus the mean
  cosine between the same photos before they were ruined. It measures how far ruining photos pulls
  different people's embeddings together.
- **UI share:** the share of different-person pairs accepted at FAR 1e-5 that contain a photo the
  unsure rule flags as unreadable. The rule flags 1% of photos, so with no cluster this share would
  be about 2%.
- **Lift:** how many points of TAR at FAR 1e-5 each fix adds. For this table each threshold is set
  on test itself, so the lifts differ slightly from the differences between columns of the table
  above, which uses val's thresholds.

| | UI tightness | UI share | Unsure rule lift | Cohort normalisation lift |
|---|---|---|---|---|
| IResNet-18, softmax | +0.30 | 3.8% | −0.5 points | +3.5 points |
| IResNet-18, ArcFace | +0.72 | 100% | **+52.4 points** | **+54.6 points** |
| DINOv2, softmax | +0.35 | 0.5% | −0.1 points | +2.7 points |
| DINOv2, ArcFace | +0.59 | 71% [49%, 94%] | +11.8 [5.2, 22.8] | +12.9 [6.4, 24.0] |

For IResNet-18 ArcFace, the different-person pairs accepted at FAR 1e-5 are built from only about
100 photos. Every one of these photos is flagged unreadable, so both photos in every pair are
flagged. For IResNet-18 softmax, the same pairs are spread over about 2,400 photos.

A difference between two combinations is treated as real only if it passes the **seed rule**:
pairing each seed of one combination with each seed of the other gives nine differences, all nine
must have the same sign, and their mean must be larger than the largest gap between two seeds of
either combination. On IResNet-18, every ArcFace-minus-softmax difference passes the seed rule
except the one in TAR at FAR 1e-4. On DINOv2 the cluster is weaker and varies more between seeds.
There, the differences in UI tightness and UI share pass the rule, and the differences in the two
fixes' lifts don't.

I looked at the 24 highest-scoring different-person pairs on val for each combination, one seed
each, in a private notebook. The notebook isn't committed, because CASIA-WebFace's licence doesn't
allow publishing its faces.

- **ArcFace loss, both backbones:** every photo in these pairs is unreadable, and the unsure rule
  flags every one. IResNet-18's 24 pairs are built from only 9 photos and DINOv2's from 13, and 5
  photos appear in both.
- **Softmax loss, both backbones:** most of these pairs are not two people who look alike. Most
  pair a mislabelled photo, one person's photo filed under someone else's name, with photos of the
  person it actually shows. On IResNet-18, 12 of the 24 pairs are one photo filed under person #311
  matched with 12 photos of person #221, and the same photo is among DINOv2's top pairs too. So the
  highest-scoring different-person pairs under softmax loss come from errors in the dataset's
  labels, not from the model.

### Why ArcFace loss forms the cluster and softmax loss doesn't

This explanation fits the measurements, but no experiment here tests it directly. ArcFace loss adds
0.5 radians (28.6°) to the angle between a photo's embedding and its own person's vector. Once
that angle passes (180° − 28.6°) / 2 = 75.7°, moving the embedding away from every person's vector
at once lowers the loss. An unreadable photo can't get close to its own person's vector (M4
measured ruined photos at about 89° from theirs). So every unreadable photo is pushed the same way,
towards the point furthest from all people's vectors, and they gather there. Softmax loss adds
nothing to the angle, so the same turning point is at 90°, which unreadable photos don't pass.

### Other measures

The same twelve models were measured in seven more ways, by `extras.py` and `robustness.py`.

- **Equal error rate:** the error rate at the threshold where FAR equals FNMR, about 10% for every
  combination. IResNet-18 softmax has the lowest (9.4%), then DINOv2 ArcFace (9.8%), IResNet-18
  ArcFace (10.1%) and DINOv2 softmax (10.6%). At FAR 1e-3, by contrast, IResNet-18 ArcFace has the
  highest TAR and IResNet-18 softmax the third highest. The combinations' curves cross, so a model
  has to be judged at the FAR it will be used at. The DET curves below plot FNMR against FAR.
  ![DET curves on test](docs/img/det_test.png)
- **How many photos the false accepts come from:** a false accept is a different-person pair that
  is accepted. At FAR 1e-5, IResNet-18 ArcFace's 3,268 false accepts on test come from only 106
  photos of 93 people. Because so many pairs share so few photos, the 95% intervals in this project
  resample people, not pairs.
- **Threshold drift:** a threshold set on val lets more different-person pairs through on test
  than its target. The FAR reached on test is 1.0 to 1.1 times the target at FAR 1e-3, and 1.2 to
  1.8 times at FAR 1e-5 (2.1 times for one seed).
- **Benchmarks:** five public sets of photo pairs, each scored by the share of pairs judged
  correctly. On LFW, mostly frontal photos of public figures, the combinations' accuracies range
  only from 98.4% to 99.1%. CFP-FP and CPLFW pair photos with different head poses, and CALFW and
  AgeDB-30 photos taken at different ages. On these four, the best and worst combination differ by
  3.1 to 8.6 points. On CPLFW, DINOv2 ArcFace scores 87.7% against IResNet-18 ArcFace's 85.6%, a
  difference LFW doesn't show.
- **Identification:** one photo of each of the 1,000 test people is enrolled, and every other photo
  is matched with the enrolled photo it is most similar to. The share matched to the right person
  (rank-1 accuracy) is 73.8% for IResNet-18 ArcFace, 70.1% for DINOv2 ArcFace, 69.3% for
  IResNet-18 softmax and 59.6% for DINOv2 softmax. Identification picks the closest enrolled photo
  and uses no threshold, so the cluster has little effect on it.
- **Degraded photos:** each pair has one photo unchanged and the other blurred, shrunk,
  JPEG-compressed or partly covered by a grey square, at rising severity. With val's threshold for
  clean photos kept, as a deployed system would keep it, softmax models accept fewer
  different-person pairs as photos get worse: their FAR falls as low as 5e-6, against a target of
  1e-4. ArcFace models accept more. IResNet-18 ArcFace's FAR rises to 1.1e-2, about 110 times the
  target, which fits a degraded photo joining the cluster and matching other people's unreadable
  photos. With the threshold reset at each severity to hold FAR at 1e-4, IResNet-18 ArcFace's TAR
  falls from 50% on clean photos to 0% under a Gaussian blur of standard deviation 2 pixels, while
  IResNet-18 softmax keeps 39%. ![Robustness on test](docs/img/x7_robustness_test.png)
- **Embedding length:** IResNet-18 ArcFace's embeddings get shorter as photos get worse, to 0.41
  of the clean length at JPEG quality 5, but longer again for the very worst photos, 1.5 times the
  clean length when shrunk to 8 pixels. The other three combinations' embeddings barely change
  length, except IResNet-18 softmax's under the grey square (0.68 of the clean length). So only in
  IResNet-18 ArcFace does embedding length follow photo quality, and even there not for the worst
  photos.

## A weakness, and generated photos that fix part of it

M7 asks whether generated training photos can fix a specific weakness. It studies IResNet-18
ArcFace with cohort normalisation, the combination with the highest TAR at FAR 1e-5 above, at FAR
1e-4. With cohort normalisation its three seeds' FNMR on val agree within 0.2 points, so a change
of a few points stands out from the differences between seeds. In this section FNMR, the share of
same-person pairs rejected, is called the **miss rate**.

### Finding the weakness, on val

Every val photo was tagged with its head turn, read by the head-pose model 6DRepNet, its sharpness
and its brightness. None of these depend on the face model. Same-person pairs were then grouped in
four ways, into 18 groups in all:

- **Turn difference:** how much further one photo's head is turned than the other's, left and
  right counted alike, cut at 10°, 20°, 30° and 40°.
- **Sharpness of the blurrier photo, brightness of the darker photo, and brightness of the
  brighter photo:** each cut at fixed shares of the photos, such as the blurriest 5%.

A rule, written in predictions.md before any group's miss rate was computed, picked the weakness:
the group whose miss rate is furthest above the miss rate of all same-person pairs. A group
qualifies only if it has at least 600 pairs from at least 50 people, its miss rate is above the
overall one for every seed, and more than half of that rise remains when pairs containing a photo
the unsure rule flags are left out. The rule picked pairs whose turns differ by 40° or more: their
miss rate is 69%, against 36% for all pairs. The miss rate rises steadily with turn difference:
26% under 10°, 33% from 10° to 20°, 41% from 20° to 30°, 51% from 30° to 40°, and 69% at 40° or
more.

### Retraining with added photos

IResNet-18 ArcFace was retrained with 89,680 photos added to its 422,091 training photos, about 10
per training person. The experiment has three **arms**, versions of the retraining that differ only
in which photos are added, and each arm was trained with three seeds. The generated photos come
from [Vec2Face+](https://github.com/HaiyuWu/Vec2Face_plus), a model that makes new photos of a
person from an existing photo of them, with the head turned as asked. The head turns in the table
are as 6DRepNet reads them.

| Added photos | From | Median head turn |
|---|---|---|
| Turned generated | Vec2Face+, from each person's 10 least-turned photos, asked for a turned head | 67° |
| Ordinary generated | Vec2Face+, from the same photos, asked for a frontal or slightly turned head | 7° |
| Turned real | Real training photos turned 40° or more, repeated: each person's own, or other people's for the 1,702 people with none | 55° |

The ordinary-generated arm shows how much of any change comes from adding generated photos at all,
rather than from the turn. The turned-real arm tests whether showing the model its existing turned
photos more often is enough.

### Result on test

Test was scored once for M7, after the comparison had been fixed on val. Each number is the mean
of three seeds, each run at its own val threshold for FAR 1e-4. The baseline is the three
IResNet-18 ArcFace models above, trained without added photos.

| | Baseline | Turned generated | Ordinary generated | Turned real |
|---|---|---|---|---|
| Miss rate, all same-person pairs | 34.5% | 33.8% | 33.7% | 37.3% |
| Miss rate, turn difference 40° or more | 69.4% | **66.5%** | 69.3% | 72.8% |
| CPLFW accuracy | 85.6% | 86.2% | 85.7% | 85.4% |

- Turned generated photos lower the miss rate on pairs whose turns differ by 40° or more by 2.8
  points. The 95% interval, from resampling test people, is −3.5 to −2.2 points; on val the change
  was −2.4. Ordinary generated photos change it by −0.1 points (−0.6 to +0.4), so the gain comes
  from the turned heads, not from adding generated photos. On CPLFW, the benchmark of pairs with
  different head poses, every turned-generated run scores above every baseline run.
- Pairs whose turns differ by 40° or more are still missed 33 points more often than pairs overall
  (66.5% against 33.8%), so the added photos fix only a small part of the weakness.
- Repeating real turned photos raises the miss rate in every turn-difference group, by 2 to 4
  points. This experiment doesn't show why.

Every group, the rule and the full tables are in [predictions.md](predictions.md#m7).

## Predictions against outcomes

[predictions.md](predictions.md) was committed before milestone M5 trained eleven of the twelve
models; the twelfth, IResNet-18 ArcFace seed 0, was trained earlier, in M4. Two of its measures
aren't used above. **Culprit overlap** is the share of a run's 450 highest-scoring
different-person pairs on val that include a photo from the same pairs of a reference run, DINOv2
ArcFace seed 0. **Emergence** is UI tightness measured after every training epoch, on 2,000 val
photos. The table compares the M5 predictions with the test results.

| Prediction | Outcome | Held? |
|---|---|---|
| ArcFace clusters and softmax doesn't, so the loss drives it | On both backbones | Yes |
| Softmax: UI share near 2% | 3.8% (IResNet-18), 0.5% (DINOv2) | Yes |
| Softmax: UI tightness low | +0.30 and +0.35, lower than ArcFace's +0.72 and +0.59 but not near 0: ruining photos pulls them together under either loss | Partly; "low" had no number |
| Softmax: unsure rule about 0, cohort normalisation small and positive | −0.5 and −0.1 points; +3.5 and +2.7 | Yes |
| IResNet-18 ArcFace: high UI tightness and share, large lifts like M4's | +0.72, 100%, +52 and +55 points | Yes |
| DINOv2 ArcFace: large lifts, as in i_use_arc_btw | +12 and +13 points, from 5 to 24 by seed | Partly: smaller, and seed-dependent |
| Culprit overlap: some, not all | ArcFace's top pairs involve the reference's photos in 63% to 68% of pairs; softmax's in 6% to 9% (on val) | Yes |
| Emergence: early for ArcFace, softmax low throughout | ArcFace pulls ahead from epoch 2 or 3; softmax stays at 0.3 to 0.46 | Partly: the epoch-1 value I cited is the same for both losses |
| Seeds land close together | Yes for IResNet-18; no for DINOv2 ArcFace (TAR at FAR 1e-5 from 30.6% to 44.0%) | Partly |

One measure, culprit overlap, was changed after seeing val and before test, to count pairs rather
than photos. The change is logged in predictions.md.

M7 made no predictions. Its rule for picking the weakness was written in predictions.md before any
group's miss rate was computed, and every later change of plan is logged there.

## Limits

- **One small dataset:** every model is trained and tested on CASIA-WebFace, which has about
  490,000 photos of 10,572 people, an estimated 9% to 13% of them filed under the wrong person.
  Larger datasets may form the cluster differently.
- **Mislabelled photos:** under softmax loss, the highest-scoring different-person pairs are
  mostly one person's photo filed under someone else (see
  [The cluster in each model](#the-cluster-in-each-model)), so softmax's TAR at FAR 1e-5 is
  probably understated. ArcFace models train on the same photos, but their cluster scores higher
  than these pairs.
- **The backbone comparison isn't clean:** DINOv2 was fine-tuned for 10 epochs with
  i_use_arc_btw's recipe, and IResNet-18 trained from scratch for 26 epochs with AdaFace's. So a
  difference between the backbones may also come from pretraining, optimiser or training schedule.
- **Three seeds per combination:** the seed rule is strict but coarse, and the spread of DINOv2
  ArcFace's results suggests three seeds may be too few for it.
- **Ruined photos stand in for unreadable ones:** the unsure direction and UI tightness use photos
  ruined on purpose. Photos that are unreadable to begin with may behave differently.
- **Synthetic degradations:** the degraded-photo tests blur, shrink, compress and cover photos in
  code. Real captures fail in other ways too.
- **M7 tries one fix on one model:** one generator, one amount of added photos (about 10 per
  person) and only IResNet-18 ArcFace. Head turn is 6DRepNet's reading, which underestimates large
  turns: a profile, truly about 90°, reads as about 61°.
- **The explanation of the cluster isn't proven:** the explanation in
  [Why ArcFace loss forms the cluster](#why-arcface-loss-forms-the-cluster-and-softmax-loss-doesnt),
  set out in more detail with M4's angle measurements in [predictions.md](predictions.md), fits
  those measurements, but no experiment here isolates it.

## Method

- **Data:** CASIA-WebFace, split by person: 9,072 people for training, 500 for val and 1,000
  for test, as in i_use_arc_btw ([datasheet](docs/casia_datasheet.md)). Up to 20 photos per
  person are scored, so the few people with hundreds of photos don't decide TAR. That gives 177
  million pairs on test.
- **IResNet-18:** written here, trained from scratch with AdaFace's recipe (SGD with momentum
  0.9, learning rate 0.1 for 512 photos a step, weight decay 5e-4, 26 epochs, the rate cut 10x at
  epochs 12, 20 and 24, horizontal flips) plus one epoch of warmup. Its benchmark scores match
  AdaFace's published IResNet-18 on CASIA-WebFace (93.1% average, against 92.8%).
- **DINOv2:** ViT-S/14 with a linear and BatchNorm neck, fine-tuned by i_use_arc_btw's code at
  its settings. The retrained seed 0 runs match i_use_arc_btw's original training logs exactly.
- **Losses:** softmax (a linear layer with no bias, then cross-entropy) and ArcFace (scale
  s = 64, margin m = 0.5 radians, then cross-entropy). The layer holding one vector per training
  person is used only in training; afterwards only the backbone, which makes the embedding, is
  kept.
- **M7:** head turn from 6DRepNet's released weights (MIT licence); sharpness is the variance of
  the Laplacian over the face, brightness its mean grey level. A generated photo was kept only if
  6DRepNet read the intended turn and Vec2Face+'s own face model still matched it to the photo it
  was made from.
- **Evaluation:** every pair of scored photos is scored. TAR at each FAR comes with a 95% interval
  from resampling people 1,000 times, and thresholds come from val. Differences between
  combinations are judged by the seed rule (see [The cluster in each model](#the-cluster-in-each-model)).
  M7 instead gives each change a 95% interval from resampling people.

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

Results are written to `outputs/m6/<split>/`: `compare/compare_<split>.md` for TAR and the
cluster measures, `extras_<split>.md` for the equal error rate, false accept counts, threshold
drift, benchmarks and identification, and `robustness_<split>.md` for the degraded-photo tests and
embedding length, each with its JSON and figures. M7's are in `outputs/m7/`: `slices_val.md` for
the weakness and `arms/arms_<split>.md` for the comparison of arms. Every number is rebuilt from
each run's saved embeddings, so a metric can be changed and rescored without the models. The
results were made on an NVIDIA RTX 5060 Ti 16 GB with driver 615.78.08, PyTorch 2.14.1 built for
CUDA 13.0, and Python 3.13.15 on Linux; another GPU may give slightly different numbers.

## Data

CASIA-WebFace: where it comes from, its licence and its known problems are in the
[datasheet](docs/casia_datasheet.md).

## Data loading

`benchmark_loader.py` measures how many training images per second can be loaded with no model
attached. It reads the whole training split (422,091 images) twice, in shuffled order, in batches
of 256 with 8 workers. Each number is the median of three runs on a Ryzen 5 7600 with 30 GB of
RAM, 16 to 17 GB of it free, and a SATA SSD (LUKS, btrfs).

| Source | Training split on disk | Epoch 1 (from disk) | Epoch 2 |
|---|---:|---:|---:|
| PNGs, decoded with Pillow | 8.2 GB | 8,900 | 18,600 |
| uint8 array, one read per image | 15.9 GB | 8,300 | 12,500 |

Epoch 1 starts with the files dropped from the page cache. By epoch 2 the PNGs are in RAM, but the
array is too big to stay there, so much of it is read from disk again. So from the second epoch on,
the PNGs are faster here; the array only wins on a machine with RAM to cache 16 GB. One of the
three PNG first epochs ran at 2,860 images per second, for a reason not yet found; the other two
ran at about 9,000.

In an earlier test on 50,000 images, reading the array through a memmap gave only 800 images per
second from disk: page faults on random rows made Linux read about 2 MB of the file per 37 KB
image.
