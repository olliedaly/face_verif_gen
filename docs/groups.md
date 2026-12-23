# Error rates by demographic group

This page compares the errors that the models of [the main comparison](comparison.md) make on eight
demographic groups. There are four models: two networks, IResNet-18 and DINOv2, each trained with
ArcFace loss and with softmax loss. Each was trained three times from different random starting points,
or seeds.

A model accepts a pair of photos as the same person when the pair's score reaches a threshold.
**FAR** (false accept rate) is the share of different-person pairs it accepts, and **FNMR** (false
non-match rate) the share of same-person pairs it rejects. The thresholds were set on **val**, photos of
500 people from CASIA-WebFace, the dataset the models were trained on. No model saw those 500 people in
training. [Cohort normalisation and the unsure rule](comparison.md#two-fixes) are two ways of scoring a
pair that allow for photos too poor to recognise anyone in.

## Data

[BFW](casia_datasheet.md#bfw) (Balanced Faces in the Wild) has 25 photos of each of 800 people, 100
people in each of eight groups: Asian, Black, Indian and White women and men, as its authors name them.
CASIA-WebFace has no such labels. An estimated 84.5% of its photos show Caucasian people, 11.3% African,
2.6% Asian and 1.6% Indian ([Wang et al., 2019](https://arxiv.org/abs/1812.00194)).

These photos are left out:

- 329 in which the detector BFW's authors used found no face.
- Every photo of 45 people who are also in CASIA-WebFace, because the models were trained on some of
  them.
- 563 **doubtful** photos, which are closer to another BFW person's average embedding than to their own
  person's. Some are filed under the wrong person. They are 0.9% of White men's photos and 4.9% of Asian
  women's.

The 45 people and the doubtful photos are found with InsightFace's
[public model](comparison.md#a-public-model-trained-on-more-people), which was trained on other photos.
That leaves 85 to 100 people and 2,062 to 2,386 photos in each group.

## Scoring

Every pair of photos within a group is scored, so the two people in a different-person pair are always
from the same group. Each group has 24,022 to 27,371 same-person pairs and 2.1 to 2.8 million
different-person pairs.

Each model uses one threshold for all eight groups, the one that accepts 1 in 10,000 different-person
pairs on val (FAR 1e-4). The other groups are compared with White men, because most of the training
photos show White people: each group's FAR is divided by White men's, and White men's FNMR is subtracted
from its FNMR. A rate is the mean of three seeds, and the 95% intervals come from resampling each
group's people.

A difference **counts** if its interval excludes no difference and all three seeds agree on its direction,
both without the doubtful photos and with them. In the tables, ▲ marks a rate that counts as higher than
White men's, and ▼ one that counts as lower. A rate with neither isn't clearly different from White men's.
The rule was written in [predictions.md](../predictions.md#bfw) before any model was scored on BFW. When
BFW's people were shuffled into eight random groups, so that no group should differ, 2.5% to 5.0% of
comparisons counted.

## IResNet-18 ArcFace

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

## All four models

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

- Black, Indian and Asian men and women have a higher FAR than White men in every row, by a factor of
  3.1 to 119. White women's FAR doesn't count as different in any row.
- The same six groups have a higher FAR than White men in all four models with the unsure rule too, and
  those differences also count. The rule rejects every pair containing an unreadable photo, so the
  differences don't come from some groups having more unreadable photos.
- The unsure rule flags far more photos of some groups in IResNet-18 softmax: 27% to 38% of Asian women's,
  depending on the seed, against 0.2% to 0.6% of White men's. With it, that model's FNMR for Asian women is
  34.4 percentage points above White men's. In IResNet-18 ArcFace it flags at most 0.34% of any group's
  photos.
- White women's FNMR is 8.3 to 10.4 percentage points above White men's in every row, and Asian women's is
  5.8 to 14.1 above in six of the eight. As trained, all four models have a lower FNMR for Indian women
  than for White men.
- With cohort normalisation, IResNet-18 ArcFace has both a higher FAR and a higher FNMR for Black and
  Asian men and women than for White men. A stricter threshold for one of these groups would lower its
  FAR but raise its FNMR further, so no separate threshold could bring both to White men's level.

IResNet-18 ArcFace has lower ratios with cohort normalisation than as trained, but its two thresholds aren't
equally strict on BFW. White men's FAR is 1 in 7,968 as trained and 1 in 1,229 with cohort normalisation. A
stricter threshold gives this model higher ratios: as trained, Asian women's is 26 at the threshold for FAR
1e-3 and 108 at the one for FAR 1e-4. The unsure rule is a fairer comparison, because White men's FAR with it
is 1 in 1,188, nearly the same as with cohort normalisation. Cohort normalisation's ratios are lower than the
unsure rule's for all six groups in every seed, such as 29 against 54 for Asian women.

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

- The test doesn't show why the rates differ. No model here was trained on equal numbers of photos from
  each group, and the groups' photos may differ in quality or in how hard they are to match.
- FARs on BFW aren't compared with val's 1 in 10,000. Val's pairs mix men and women, and its photos come
  from the dataset the models were trained on. White men's FAR is above 1 in 10,000 in every row too.
- With 85 to 100 people in each group, the intervals are wide. A difference that doesn't count isn't
  evidence that two groups have the same rate.
- The tables hold 56 comparisons for each rate, and by the shuffles about two of them would count by
  chance.
- BFW's authors gave each person one of eight labels, using classifiers and then checking by hand. The
  labels are broad, and pairs of people from two different groups weren't scored.
- Some doubtful photos may be filed correctly and only be hard to recognise. Leaving them out lowers a
  group's FNMR, most in the groups with the most of them.

`bfw.py` makes the tables on this page ([commands](rerun.md)). Its report also has every model's rates with
the unsure rule and at the threshold for FAR 1e-3.
