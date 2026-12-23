# Error rates by demographic group

This page compares the errors that the models of [the main comparison](comparison.md) make on eight
demographic groups. All four models are less accurate for Asian, Black and Indian people than for White
men, at every threshold tested. With 1 in 10,000 pairs of different people accepted in every group, the
best of them rejects 34.8% of White men's same-person pairs and 78.7% of Asian women's. The differences
remain when only sharp, large or easily recognised photos are used, and cohort normalisation doesn't
remove them.

The four models are two networks, IResNet-18 and DINOv2, each trained with ArcFace loss and with softmax
loss. Each was trained three times from different random starting points, or seeds.

A model accepts a pair of photos as the same person when the pair's score reaches a threshold. **FAR**
(false accept rate) is the share of different-person pairs it accepts, and **FNMR** (false non-match
rate) the share of same-person pairs it rejects. [Cohort normalisation and the unsure
rule](comparison.md#two-fixes) are two ways of scoring a pair that allow for photos too poor to recognise
anyone in.

The groups are compared in two ways:

- [With one threshold for all groups](#one-threshold-for-all-groups), as in a deployed system. A group
  can then differ in both its FAR and its FNMR. This was planned before any model was scored on these
  photos.
- [With the same FAR in every group](#the-same-far-in-every-group), by giving each group a threshold of
  its own. Only FNMR can then differ, so one number says how accurate a model is for a group. This was
  added after the first comparison's results were seen.

## Data

[BFW](casia_datasheet.md#bfw) (Balanced Faces in the Wild) has 25 photos of each of 800 people, 100
people in each of eight groups: Asian, Black, Indian and White women and men, as its authors name them.
The models were trained on CASIA-WebFace, which has no such labels. By [an estimate made for this
page](#groups-in-the-training-photos), 83% of its training photos show White people, 9% Black, 6% Indian
and 3% Asian.

These photos are left out:

- 329 in which the detector BFW's authors used found no face.
- Every photo of 45 people who are also in CASIA-WebFace, because the models were trained on some of
  them.
- 563 **doubtful** photos, which are closer to another BFW person's average embedding than to their own
  person's. Some are filed under the wrong person. They are 0.9% of White men's photos and 4.9% of Asian
  women's.

The 45 people and the doubtful photos are found with InsightFace's [public
model](comparison.md#a-public-model-trained-on-more-people), which was trained on other photos. That
leaves 85 to 100 people and 2,062 to 2,386 photos in each group.

## Scoring

Every pair of photos within a group is scored, so the two people in a different-person pair are always
from the same group. Each group has 24,022 to 27,371 same-person pairs and 2.1 to 2.8 million
different-person pairs.

The other groups are compared with White men, because most of the training photos show White people: each
group's FAR is divided by White men's, and White men's FNMR is subtracted from its FNMR. A rate is the
mean of three seeds, and the 95% intervals come from resampling each group's people.

A difference **counts** if its interval excludes no difference and all three seeds agree on its
direction, both without the doubtful photos and with them. In the tables, ▲ marks a rate that counts as
higher than White men's, and ▼ one that counts as lower. A rate with neither isn't clearly different from
White men's. The rule was written in [predictions.md](../predictions.md#bfw) before any model was scored
on BFW. When BFW's people were shuffled into eight random groups, so that no group should differ, 3.6% of
the comparisons with one threshold counted (210 shuffles), and 3.4% of those with the same FAR in every
group (100 shuffles).

## One threshold for all groups

Each model uses the threshold that accepts 1 in 10,000 different-person pairs (FAR 1e-4) on **val**,
photos of 500 people from CASIA-WebFace whom no model saw in training.

### IResNet-18 ArcFace

With cohort normalisation:

| Group | FAR | Divided by White men's (95% interval) | FNMR | Minus White men's, in percentage points (95% interval) |
|---|---|---|---|---|
| White&nbsp;men | 0.081% (1&nbsp;in&nbsp;1,229) |  | 22.5% |  |
| White&nbsp;women | 0.059% (1&nbsp;in&nbsp;1,703) | 0.7× (0.4× to 1.3×) | 31.2% | ▲&nbsp;+8.7 (+4.2 to +13.1) |
| Black&nbsp;men | 0.856% (1&nbsp;in&nbsp;117) | ▲&nbsp;11× (5.8× to 18×) | 27.5% | ▲&nbsp;+5.0 (+0.5 to +9.4) |
| Black&nbsp;women | 0.333% (1&nbsp;in&nbsp;300) | ▲&nbsp;4.1× (2.3× to 7.1×) | 28.9% | ▲&nbsp;+6.4 (+1.8 to +11.2) |
| Indian&nbsp;men | 0.624% (1&nbsp;in&nbsp;160) | ▲&nbsp;7.7× (4.3× to 14×) | 20.4% | −2.1 (−6.3 to +2.1) |
| Indian&nbsp;women | 2.987% (1&nbsp;in&nbsp;33) | ▲&nbsp;37× (20× to 65×) | 18.7% | −3.8 (−7.9 to +0.4) |
| Asian&nbsp;men | 0.854% (1&nbsp;in&nbsp;117) | ▲&nbsp;11× (5.9× to 18×) | 29.3% | ▲&nbsp;+6.8 (+1.6 to +11.8) |
| Asian&nbsp;women | 2.393% (1&nbsp;in&nbsp;42) | ▲&nbsp;29× (17× to 52×) | 32.8% | ▲&nbsp;+10.3 (+5.7 to +14.9) |

As trained:

| Group | FAR | Divided by White men's (95% interval) | FNMR | Minus White men's, in percentage points (95% interval) |
|---|---|---|---|---|
| White&nbsp;men | 0.013% (1&nbsp;in&nbsp;7,968) |  | 37.0% |  |
| White&nbsp;women | 0.008% (1&nbsp;in&nbsp;12,358) | 0.6× (0.3× to 1.7×) | 47.0% | ▲&nbsp;+9.9 (+4.7 to +14.8) |
| Black&nbsp;men | 0.326% (1&nbsp;in&nbsp;306) | ▲&nbsp;26× (11× to 68×) | 40.4% | +3.4 (−2.0 to +8.4) |
| Black&nbsp;women | 0.083% (1&nbsp;in&nbsp;1,208) | ▲&nbsp;6.6× (2.8× to 17×) | 42.5% | +5.4 (−0.2 to +11.1) |
| Indian&nbsp;men | 0.161% (1&nbsp;in&nbsp;622) | ▲&nbsp;13× (5.4× to 34×) | 32.7% | −4.4 (−9.2 to +0.6) |
| Indian&nbsp;women | 1.491% (1&nbsp;in&nbsp;67) | ▲&nbsp;119× (50× to 311×) | 27.7% | ▼&nbsp;−9.3 (−14.1 to −4.4) |
| Asian&nbsp;men | 0.268% (1&nbsp;in&nbsp;373) | ▲&nbsp;21× (9.1× to 53×) | 41.9% | +4.9 (−1.1 to +10.7) |
| Asian&nbsp;women | 1.355% (1&nbsp;in&nbsp;74) | ▲&nbsp;108× (49× to 286×) | 44.1% | ▲&nbsp;+7.1 (+1.9 to +12.3) |

### All four models

FAR divided by White men's:

| Model | White men's FAR | White women | Black men | Black women | Indian men | Indian women | Asian men | Asian women |
|---|---|---|---|---|---|---|---|---|
| IResNet-18 ArcFace, as trained | 0.013% | 0.6× | ▲&nbsp;26× | ▲&nbsp;6.6× | ▲&nbsp;13× | ▲&nbsp;119× | ▲&nbsp;21× | ▲&nbsp;108× |
| IResNet-18 ArcFace, cohort normalisation | 0.081% | 0.7× | ▲&nbsp;11× | ▲&nbsp;4.1× | ▲&nbsp;7.7× | ▲&nbsp;37× | ▲&nbsp;11× | ▲&nbsp;29× |
| IResNet-18 softmax, as trained | 0.096% | 0.7× | ▲&nbsp;24× | ▲&nbsp;9.1× | ▲&nbsp;12× | ▲&nbsp;66× | ▲&nbsp;31× | ▲&nbsp;109× |
| IResNet-18 softmax, cohort normalisation | 0.077% | 0.9× | ▲&nbsp;8.4× | ▲&nbsp;4.1× | ▲&nbsp;9.8× | ▲&nbsp;42× | ▲&nbsp;11× | ▲&nbsp;28× |
| DINOv2 ArcFace, as trained | 0.053% | 1.3× | ▲&nbsp;16× | ▲&nbsp;8.1× | ▲&nbsp;22× | ▲&nbsp;94× | ▲&nbsp;25× | ▲&nbsp;71× |
| DINOv2 ArcFace, cohort normalisation | 0.078% | 1.1× | ▲&nbsp;11× | ▲&nbsp;6.0× | ▲&nbsp;13× | ▲&nbsp;45× | ▲&nbsp;14× | ▲&nbsp;37× |
| DINOv2 softmax, as trained | 0.140% | 0.9× | ▲&nbsp;15× | ▲&nbsp;7.0× | ▲&nbsp;8.5× | ▲&nbsp;39× | ▲&nbsp;24× | ▲&nbsp;62× |
| DINOv2 softmax, cohort normalisation | 0.224% | 1.1× | ▲&nbsp;7.0× | ▲&nbsp;3.1× | ▲&nbsp;5.0× | ▲&nbsp;17× | ▲&nbsp;5.5× | ▲&nbsp;14× |

FNMR minus White men's, in percentage points:

| Model | White men's FNMR | White women | Black men | Black women | Indian men | Indian women | Asian men | Asian women |
|---|---|---|---|---|---|---|---|---|
| IResNet-18 ArcFace, as trained | 37.0% | ▲&nbsp;+9.9 | +3.4 | +5.4 | −4.4 | ▼&nbsp;−9.3 | +4.9 | ▲&nbsp;+7.1 |
| IResNet-18 ArcFace, cohort normalisation | 22.5% | ▲&nbsp;+8.7 | ▲&nbsp;+5.0 | ▲&nbsp;+6.4 | −2.1 | −3.8 | ▲&nbsp;+6.8 | ▲&nbsp;+10.3 |
| IResNet-18 softmax, as trained | 33.1% | ▲&nbsp;+8.3 | −5.1 | +0.3 | −7.1 | ▼&nbsp;−11.6 | −4.2 | −5.2 |
| IResNet-18 softmax, cohort normalisation | 29.5% | ▲&nbsp;+8.3 | ▲&nbsp;+8.1 | ▲&nbsp;+7.6 | −3.9 | −6.0 | +5.1 | ▲&nbsp;+10.9 |
| DINOv2 ArcFace, as trained | 32.4% | ▲&nbsp;+9.1 | +4.8 | +4.4 | −7.3 | ▼&nbsp;−9.5 | +1.6 | ▲&nbsp;+5.8 |
| DINOv2 ArcFace, cohort normalisation | 28.7% | ▲&nbsp;+10.4 | ▲&nbsp;+6.4 | ▲&nbsp;+6.5 | −5.1 | −5.1 | +4.8 | ▲&nbsp;+10.7 |
| DINOv2 softmax, as trained | 43.0% | ▲&nbsp;+8.6 | −5.1 | +0.4 | −6.8 | ▼&nbsp;−8.4 | −3.3 | −1.9 |
| DINOv2 softmax, cohort normalisation | 36.0% | ▲&nbsp;+10.0 | +2.5 | ▲&nbsp;+7.9 | −4.0 | −2.2 | ▲&nbsp;+8.0 | ▲&nbsp;+14.1 |

- Black, Indian and Asian men and women have a higher FAR than White men in every row, by a factor of 3.1
  to 119. White women's FAR doesn't count as different in any row.
- The same six groups have a higher FAR than White men in all four models with the unsure rule too, and
  those differences also count. The rule rejects every pair containing an unreadable photo, so the
  differences don't come from some groups having more unreadable photos.
- The unsure rule flags far more photos of some groups in IResNet-18 softmax: 27% to 38% of Asian
  women's, depending on the seed, against 0.2% to 0.6% of White men's. With it, that model's FNMR for
  Asian women is 34.4 percentage points above White men's. In IResNet-18 ArcFace it flags at most 0.34%
  of any group's photos.
- White women's FNMR is 8.3 to 10.4 percentage points above White men's in every row, and Asian women's
  is 5.8 to 14.1 above in six of the eight. As trained, all four models have a lower FNMR for Indian
  women than for White men.

IResNet-18 ArcFace has lower ratios with cohort normalisation than as trained, but its two thresholds
aren't equally strict on BFW. White men's FAR is 1 in 7,968 as trained and 1 in 1,229 with cohort
normalisation. A stricter threshold gives this model higher ratios: as trained, Asian women's is 26 at
the threshold for FAR 1e-3 and 108 at the one for FAR 1e-4. The unsure rule is a fairer comparison,
because White men's FAR with it is 1 in 1,188, nearly the same as with cohort normalisation. Cohort
normalisation's ratios are lower than the unsure rule's for all six groups in every seed, such as 29
against 54 for Asian women.

## The same FAR in every group

With one threshold, a group's FNMR also depends on how strict that threshold is for the group. For
example, IResNet-18 ArcFace with cohort normalisation rejects 18.7% of Indian women's same-person pairs
and 22.5% of White men's, but at a threshold that accepts 1 in 33 of Indian women's different-person
pairs and only 1 in 1,229 of White men's.

Here each group has a threshold of its own, the lowest that keeps its FAR at or under 1 in 10,000, 1 in
1,000, 1 in 100 or 1 in 10. The photos, the resampled people and the rule for a difference that counts
are the same as above, and the thresholds are set again in each resample. A deployed system couldn't use
these thresholds, because they are set on the photos being scored and it wouldn't know a person's group.
They only make the groups comparable.

FNMR with a FAR of 1 in 10,000 in every group:

| Model | White men | White women | Black men | Black women | Indian men | Indian women | Asian men | Asian women |
|---|---|---|---|---|---|---|---|---|
| IResNet-18 ArcFace, as trained | 38.2% | 44.9% | ▲&nbsp;70.3% | ▲&nbsp;57.0% | ▲&nbsp;50.7% | ▲&nbsp;65.3% | ▲&nbsp;64.6% | ▲&nbsp;82.1% |
| IResNet-18 ArcFace, cohort normalisation | 34.8% | ▲&nbsp;42.2% | ▲&nbsp;62.7% | ▲&nbsp;54.0% | ▲&nbsp;45.8% | ▲&nbsp;58.2% | ▲&nbsp;61.7% | ▲&nbsp;78.7% |
| IResNet-18 softmax, as trained | 50.1% | 56.2% | ▲&nbsp;78.5% | ▲&nbsp;72.8% | ▲&nbsp;64.2% | ▲&nbsp;77.6% | ▲&nbsp;77.6% | ▲&nbsp;90.3% |
| IResNet-18 softmax, cohort normalisation | 42.8% | ▲&nbsp;53.0% | ▲&nbsp;74.3% | ▲&nbsp;63.7% | ▲&nbsp;57.3% | ▲&nbsp;68.1% | ▲&nbsp;72.4% | ▲&nbsp;88.4% |
| DINOv2 ArcFace, as trained | 44.7% | ▲&nbsp;55.7% | ▲&nbsp;78.8% | ▲&nbsp;68.9% | ▲&nbsp;62.3% | ▲&nbsp;77.3% | ▲&nbsp;73.7% | ▲&nbsp;88.9% |
| DINOv2 ArcFace, cohort normalisation | 42.6% | ▲&nbsp;55.7% | ▲&nbsp;75.1% | ▲&nbsp;68.7% | ▲&nbsp;57.0% | ▲&nbsp;71.2% | ▲&nbsp;72.2% | ▲&nbsp;88.7% |
| DINOv2 softmax, as trained | 66.2% | 70.1% | ▲&nbsp;85.6% | ▲&nbsp;82.9% | ▲&nbsp;76.0% | ▲&nbsp;88.3% | ▲&nbsp;86.2% | ▲&nbsp;95.4% |
| DINOv2 softmax, cohort normalisation | 62.6% | ▲&nbsp;73.0% | ▲&nbsp;86.1% | ▲&nbsp;81.1% | ▲&nbsp;71.2% | ▲&nbsp;84.0% | ▲&nbsp;87.2% | ▲&nbsp;95.9% |

FNMR of IResNet-18 ArcFace with cohort normalisation, at each FAR:

| Group | 1&nbsp;in&nbsp;10,000 | 1&nbsp;in&nbsp;1,000 | 1&nbsp;in&nbsp;100 | 1&nbsp;in&nbsp;10 |
|---|---|---|---|---|
| White&nbsp;men | 34.8% | 21.4% | 10.0% | 2.5% |
| White&nbsp;women | ▲&nbsp;42.2% | ▲&nbsp;27.7% | ▲&nbsp;14.0% | 3.7% |
| Black&nbsp;men | ▲&nbsp;62.7% | ▲&nbsp;45.6% | ▲&nbsp;26.2% | ▲&nbsp;8.9% |
| Black&nbsp;women | ▲&nbsp;54.0% | ▲&nbsp;37.9% | ▲&nbsp;20.7% | ▲&nbsp;6.7% |
| Indian&nbsp;men | ▲&nbsp;45.8% | ▲&nbsp;31.5% | ▲&nbsp;17.7% | ▲&nbsp;6.1% |
| Indian&nbsp;women | ▲&nbsp;58.2% | ▲&nbsp;43.0% | ▲&nbsp;26.4% | ▲&nbsp;10.6% |
| Asian&nbsp;men | ▲&nbsp;61.7% | ▲&nbsp;45.4% | ▲&nbsp;28.1% | ▲&nbsp;11.3% |
| Asian&nbsp;women | ▲&nbsp;78.7% | ▲&nbsp;61.8% | ▲&nbsp;41.1% | ▲&nbsp;18.9% |

- Black, Indian and Asian men's and women's FNMR is higher than White men's in all 192 comparisons: six
  groups and four models, as trained and with cohort normalisation, at four FARs. Every one counts.
- White women's counts as higher in 23 of 32.
- Asian women have the highest FNMR in every row of the first table.
- Cohort normalisation doesn't remove the differences. It lowers IResNet-18 ArcFace's FNMR at 1 in 10,000
  from 38.2% to 34.8% for White men and from 82.1% to 78.7% for Asian women.

## Photo quality

Some groups have worse photos than others, which could explain the differences. So the comparison above
was repeated on three parts of the photos that aren't doubtful:

- **Sharper half:** the half that changes most when it is blurred again, as a photo that is already
  blurred changes little ([Crete et al., 2007](https://hal.science/hal-00232709)).
- **Not enlarged:** the face spans at least 112 pixels in the original photo, the size of the models'
  input. Smaller faces were enlarged to fit.
- **Identified:** InsightFace's public model accepts the photo with at least half of the person's other
  photos, at its own threshold for FAR 1e-4 on val.

The FNMRs are of IResNet-18 ArcFace with cohort normalisation at 1 in 10,000. The last column counts the
192 comparisons above in which the interval excludes no difference and all three seeds agree.

| Photos | Number of White men's | Number of Asian women's | White men's FNMR | Asian women's FNMR | Comparisons with a higher FNMR than White men's |
|---|---|---|---|---|---|
| All that aren't doubtful | 2,317 | 2,260 | 34.8% | 78.7% | 192 of 192 |
| Sharper half | 1,454 | 913 | 31.3% | 79.6% | 191 of 192 |
| Not enlarged | 1,357 | 1,362 | 22.9% | 74.2% | 192 of 192 |
| Identified | 2,264 | 1,998 | 32.3% | 74.6% | 192 of 192 |

One doesn't hold: DINOv2 softmax's with cohort normalisation for Indian men, on the sharper half at 1 in
10,000. There the difference is +5.0 percentage points (−1.5 to +13.0).

So blurred photos, small faces and photos that are hard to recognise don't explain the differences. Head
turn, lighting and age weren't tested.

## Groups in the training photos

`training_groups.py` estimates how many of the training photos show each group. A classifier learns the
eight groups from BFW's photos and its authors' labels, then labels up to 20 photos of each training
person.

- Its input is the features of DINOv2 ViT-B/14, a network trained on images of every kind. A face
  recognition model's embeddings were tried first and worked less well, as they are trained to tell
  people apart, not groups.
- A person's probability of each group combines all of their photos.
- Most of the training people are White, so even a few of them put in the wrong group would outnumber a
  small group's own people. The totals are corrected for this with a standard method ([Saerens et al.,
  2002](https://doi.org/10.1162/089976602753284446)).

| Group | Share of training people (95% interval) | Share of training photos (95% interval) |
|---|---|---|
| White&nbsp;men | 47.5% (43.1% to 49.2%) | 45.0% (41.3% to 46.3%) |
| White&nbsp;women | 33.6% (30.7% to 35.8%) | 37.8% (34.9% to 39.8%) |
| Black&nbsp;men | 5.4% (5.1% to 5.6%) | 5.0% (4.7% to 5.1%) |
| Black&nbsp;women | 3.5% (3.1% to 4.0%) | 3.9% (3.5% to 4.5%) |
| Indian&nbsp;men | 2.9% (1.4% to 7.1%) | 2.3% (1.1% to 5.8%) |
| Indian&nbsp;women | 3.6% (1.3% to 6.6%) | 3.3% (1.1% to 6.3%) |
| Asian&nbsp;men | 1.7% (1.6% to 2.0%) | 1.3% (1.1% to 1.5%) |
| Asian&nbsp;women | 1.6% (1.3% to 2.2%) | 1.3% (1.0% to 1.8%) |

Only these totals are saved, and no person's estimated group.

Three checks, each with a classifier trained on other people:

- Of BFW's 800 people, 776 are put in the right group. 784 are given the right ethnicity, and 792 the
  right gender.
- Of the 45 people who are in both datasets, 44 are put in the right group from their CASIA-WebFace
  photos.
- When BFW's people are weighted to have the shares in the table, the method finds every share to within
  0.6 percentage points.

Two published estimates, made with other classifiers, are similar:

| Estimate | White | Black | Indian | Asian | Women |
|---|---|---|---|---|---|
| This page | 82.8% | 9.0% | 5.7% | 2.6% | 46.4% |
| [Wang et al., 2019](https://arxiv.org/abs/1812.00194) | 84.5% | 11.3% | 1.6% | 2.6% | not given |
| [Huber et al., 2023](https://arxiv.org/abs/2311.03970) | 80.5% | 11.5% | 3.6% | 4.5% | 44.8% |

The Indian shares are the least certain. Their intervals are the widest, and both published estimates are
lower. The classifier has to put everyone in one of BFW's eight groups, so people from none of them, such
as Middle Eastern or Latino people, are counted in whichever group it finds nearest.

### Shares and error rates

The shares match the error rates only in part. This compares them with the FNMRs at the same FAR, 1 in
10,000:

- White people have most of the training photos and the lowest FNMRs. White men and White women have the
  two lowest in 7 of the table's 8 rows.
- Among the other six groups, the share doesn't predict the order. More of the training photos show Black
  men (5.0%) than Indian men (2.3%), but Black men's FNMR is higher in all 8 rows. With IResNet-18
  ArcFace and cohort normalisation it is 16.9 percentage points higher (10.4 to 22.5). Over all models,
  both scorings and the four FARs, 27 of the 32 differences between these two groups count.
- Asian men and Asian women each have about 1.3% of the training photos, but Asian women's FNMR is higher
  in all 8 rows.

No model here was trained on equal numbers of people from each group, so this doesn't show how much of
the differences the shares cause. Wang et al. did train one. They used a test set with four groups, RFW.
An ArcFace model trained on CASIA-WebFace was 4.2 percentage points less accurate for Indian people than
for Caucasian people, 7.2 for African and 8.2 for Asian. Trained on as many people from each group, it
was 0.9, 2.9 and 3.3 less accurate. Its training photos weren't the same ones, but this suggests that the
shares cause much of the differences and not all of them.

## The web demo

The [web demo](https://olliedaly.github.io/face_verif_gen/) runs the [8-bit version](quantisation.md) of
IResNet-18 ArcFace, seed 0, with the unsure rule. It answers at two thresholds, set for FAR 1e-3 and FAR
1e-4 on val. These are the shares of different-person pairs it accepts on BFW:

| Group | At the threshold for 1&nbsp;in&nbsp;1,000 on val | At the threshold for 1&nbsp;in&nbsp;10,000 on val |
|---|---|---|
| White&nbsp;men | 1&nbsp;in&nbsp;177 | 1&nbsp;in&nbsp;1,255 |
| White&nbsp;women | 1&nbsp;in&nbsp;189 | 1&nbsp;in&nbsp;1,598 |
| Black&nbsp;men | 1&nbsp;in&nbsp;20 | 1&nbsp;in&nbsp;85 |
| Black&nbsp;women | 1&nbsp;in&nbsp;48 | 1&nbsp;in&nbsp;296 |
| Indian&nbsp;men | 1&nbsp;in&nbsp;26 | 1&nbsp;in&nbsp;124 |
| Indian&nbsp;women | 1&nbsp;in&nbsp;7 | 1&nbsp;in&nbsp;21 |
| Asian&nbsp;men | 1&nbsp;in&nbsp;18 | 1&nbsp;in&nbsp;83 |
| Asian&nbsp;women | 1&nbsp;in&nbsp;7 | 1&nbsp;in&nbsp;23 |

## Limits

- The test doesn't show why the models are less accurate for some groups. No model here was trained on
  equal numbers of photos from each group, and the groups' photos may differ in ways that weren't tested.
- The comparison at the same FAR, the photo quality test and the training shares were added after the
  first results were seen. Only the rule for a difference that counts was written beforehand.
- FARs on BFW aren't compared with val's 1 in 10,000. Val's pairs mix men and women, and its photos come
  from the dataset the models were trained on. With one threshold, White men's FAR is above 1 in 10,000
  in every row too.
- With 85 to 100 people in each group, the intervals are wide. A difference that doesn't count isn't
  evidence that two groups have the same rate.
- The two tables of all four models with one threshold hold 56 comparisons each, and by the shuffles
  about two in each would count by chance.
- The 192 comparisons at the same FAR aren't independent. All are with White men, and every model is
  scored on the same photos. If BFW's White men happened to be easy to recognise, many comparisons would
  count together. In the shuffles, each random group was compared in 24 ways: four models, two scorings,
  and FARs of 1 in 10,000, 1 in 1,000 and 1 in 20. In the most extreme shuffle 61% of the comparisons
  counted, but only 1 of the 700 random groups counted in all of its 24. All six real groups count in all
  of theirs.
- BFW's authors gave each person one of eight labels, using classifiers and then checking by hand. The
  labels are broad, and pairs of people from two different groups weren't scored.
- Some doubtful photos may be filed correctly and only be hard to recognise. Leaving them out lowers a
  group's FNMR, most in the groups with the most of them.

`bfw.py` makes the tables with one threshold, `bfw_same_far.py` those with the same FAR in every group,
and `training_groups.py` the training shares ([commands](rerun.md)). Their reports have three things that
aren't shown here: the rates with the unsure rule, those at the threshold for FAR 1e-3, and all four
models' FNMRs at the other three FARs.
