# Turned heads and generated photos

IResNet-18 ArcFace is a face verification network trained from scratch with ArcFace loss
([comparison.md](comparison.md)), in three copies, or seeds, that differ only in their random
starting point. **FAR** (false accept rate) is the share of different-person pairs a model accepts,
and **FNMR** (false non-match rate) the share of same-person pairs it rejects. **TAR** (true accept
rate) is 1 − FNMR. Settings are chosen on **val**, 500 people, and results come from **test**, 1,000
others. No model saw either group in training. [Cohort normalisation and the unsure
rule](comparison.md#two-fixes) are two ways of turning a pair's similarity into a decision that
allow for photos too poor to recognise anyone in.

M7, the seventh of the project's eight milestones, asks whether generated training photos can fix a
specific weakness. It studies IResNet-18 ArcFace with cohort normalisation, the combination with the
highest TAR at FAR 1e-5, at FAR 1e-4.
With cohort normalisation its three seeds' FNMR on val agree within 0.2 percentage points, so a change of a
few percentage points stands out from the differences between seeds.

## Finding the weakness, on val

Every val photo was tagged with its head turn, read by the head-pose model 6DRepNet, its sharpness
and its brightness. None of these depend on the face model. Same-person pairs were then grouped in
four ways, into 18 groups in all:

- **Turn difference:** how much further one photo's head is turned than the other's, left and
  right counted alike, cut at 10°, 20°, 30° and 40°.
- **Sharpness of the blurrier photo, brightness of the darker photo, and brightness of the
  brighter photo:** each cut at fixed shares of the photos, such as the blurriest 5%.

A rule, written in predictions.md before any group's FNMR was computed, picked the weakness: the
group whose FNMR is furthest above the FNMR of all same-person pairs. A group qualifies only if it
has at least 600 pairs from at least 50 people, its FNMR is above the overall one for every seed,
and more than half of that rise remains when pairs containing a photo the unsure rule flags are
left out. The rule picked pairs whose turns differ by 40° or more: their FNMR is 69%, against 36%
for all pairs. FNMR rises steadily with turn difference: 26% under 10°, 33% from 10° to 20°, 41%
from 20° to 30°, 51% from 30° to 40°, and 69% at 40° or more.

## Retraining with added photos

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

## Result on test

Test was scored once for M7, after the comparison had been fixed on val. Each number is the mean
of three seeds, each run at its own val threshold for FAR 1e-4. The baseline is the three
IResNet-18 ArcFace models of [the main comparison](comparison.md), trained without added photos.

| | Baseline | Turned generated | Ordinary generated | Turned real |
|---|---|---|---|---|
| FNMR, all same-person pairs | 34.5% | 33.8% | 33.7% | 37.3% |
| FNMR, turn difference 40° or more | 69.4% | **66.5%** | 69.3% | 72.8% |
| CPLFW accuracy | 85.6% | 86.2% | 85.7% | 85.4% |

- Turned generated photos lower FNMR on pairs whose turns differ by 40° or more by 2.8 percentage points.
  The 95% interval, from resampling test people, is −3.5 to −2.2 percentage points; on val the change was
  −2.4. Ordinary generated photos change it by −0.1 percentage points (−0.6 to +0.4), so the gain comes
  from the turned heads, not from adding generated photos. On CPLFW, the benchmark of pairs with
  different head poses, every turned-generated run scores above every baseline run.
- After retraining with turned generated photos, FNMR on these pairs is still 32.7 percentage points above
  FNMR on all pairs (66.5% against 33.8%).
- Repeating real turned photos raises FNMR in every turn-difference group, by 2 to 4 percentage points.

Every group, the rule and the full tables are in [predictions.md](../predictions.md#m7).

M7 made no predictions. Its rule for picking the weakness was written in predictions.md before any
group's FNMR was computed, and every later change of plan is logged there.

## NASA photos

CASIA-WebFace's photos can't be published, so `nasa_photos.py` scores photos that can: public-domain NASA
photos of the astronauts Sally Ride (10 photos) and Judith Resnik (11), from Wikimedia Commons. The
selection rules were fixed before the set was scored. The detector's best face must be the astronaut's,
with the eyes at least 20 pixels apart in a copy 1,280 pixels wide, nothing covering the face, and no
shot used twice.

Every pair is scored at three stages, by three seeds each, at each run's own val threshold: IResNet-18
ArcFace as trained, by cosine; the same runs with cohort normalisation; and the runs retrained with
turned generated photos, with cohort normalisation. The figure shows the last two stages, for each portrait
against the same astronaut's other photos at FAR 1e-4, the FAR the arms are compared at on test.

![Each portrait against the same astronaut's other photos, without and with generated turned heads added to training](img/nasa_photos.jpg)

Pairs accepted at FAR 1e-5, by each of the three seeds:

| Pairs | Number | As trained | With cohort normalisation | Retrained with generated turned heads |
|---|---|---|---|---|
| Same person, all pairs | 100 | 1, 0, 0 | 70, 72, 64 | 61, 72, 67 |
| Same person, head turns 0° to 20° apart | 54 | 1, 0, 0 | 44, 45, 44 | 39, 44, 41 |
| Same person, head turns 20° to 40° apart | 35 | 0, 0, 0 | 24, 26, 18 | 21, 25, 23 |
| Same person, head turns 40° or more apart | 11 | 0, 0, 0 | 2, 1, 2 | 1, 3, 3 |
| Different people | 110 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |

Pairs accepted at FAR 1e-4:

| Pairs | Number | As trained | With cohort normalisation | Retrained with generated turned heads |
|---|---|---|---|---|
| Same person, all pairs | 100 | 69, 71, 58 | 80, 79, 79 | 78, 81, 82 |
| Same person, head turns 0° to 20° apart | 54 | 44, 45, 40 | 48, 49, 50 | 49, 50, 50 |
| Same person, head turns 20° to 40° apart | 35 | 24, 26, 16 | 30, 28, 26 | 28, 28, 29 |
| Same person, head turns 40° or more apart | 11 | 1, 0, 2 | 2, 2, 3 | 1, 3, 3 |
| Different people | 110 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |

Cohort normalisation raises the number of same-person pairs accepted for every seed at both FARs. The
change from retraining differs in sign between seeds: at FAR 1e-4 and turn differences of 40° or more,
the seeds go from 2, 2 and 3 pairs of 11 to 1, 3 and 3. No same-person pair goes from rejected by all
three seeds to accepted by all three at either FAR. At FAR 1e-5, two go the other way, both with the same
photo of Resnik (NARA 17472594, turned 21°). The 2.8 percentage points measured on test would be a third of a pair
in 11.

Neither astronaut appears to be among the training people. In seed 0, the average embedding of each
astronaut's photos was compared with that of two photos of each training person. The highest cosine is
0.42 for Ride and 0.50 for Resnik. For 300 test people, who are not in training, the median highest
cosine is 0.44 and the 95th percentile 0.53.

The sources, with the number of seeds that accept each photo and the portrait as the same person at FAR
1e-4. The portraits are [Ride, 1979](https://commons.wikimedia.org/wiki/File:Sally_Ride_1979.jpg) and
[Resnik, 1978](https://commons.wikimedia.org/wiki/File:Judith_A._Resnik,_official_portrait.jpg).

| Photo | Head turn | As trained | With cohort normalisation | Retrained with generated turned heads |
|---|---|---|---|---|
| [Ride, portrait, 1984](https://commons.wikimedia.org/wiki/File:Sally_Ride_%281984%29.jpg) | 1° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Ride, STS-7 flight deck with calculators, 1983](https://commons.wikimedia.org/wiki/File:Dr._Sally_Ride_in_Space_Shuttle_cockpit_on_mission_STS-7_%281983%29_with_three_levitating_calculators_HP-41C.jpg) | 6° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Ride, in a T-38 jet, 1983](https://commons.wikimedia.org/wiki/File:Astronaut_Sally_K._Ride%2C_STS-7_mission_specialist%2C_in_a_T-38_jet.jpg) | 14° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Ride, STS-7 middeck, 1983](https://commons.wikimedia.org/wiki/File:Ride_on_the_Middeck_-_GPN-2000-001081.jpg) | 16° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Ride, STS-7 aft flight deck, S07-02-007](https://commons.wikimedia.org/wiki/File:S07-02-007_-_STS-007_-_Mission_Specialist_%28MS%29_Ride_on_aft_flight_deck_-_DPLA_-_afdb730fcf3edd3517094609e507e141.jpg) | 20° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Ride, STS-7 flight deck, NARA 541940](https://commons.wikimedia.org/wiki/File:Sally_Ride%2C_America%27s_first_woman_astronaut_communicates_with_ground_controllers_from_the_flight_deck_-_NARA_-_541940.jpg) | 29° | 2 of 3 | 3 of 3 | 3 of 3 |
| [Ride, STS-7 aft flight deck, S07-02-031](https://commons.wikimedia.org/wiki/File:S07-02-031_-_STS-007_-_Mission_Specialist_%28MS%29_Ride_on_aft_flight_deck_-_DPLA_-_81b5e65484920e048f1da80d496237c2.jpg) | 40° | 2 of 3 | 3 of 3 | 3 of 3 |
| [Ride, STS-7 flight deck, GPN-2000-001083](https://commons.wikimedia.org/wiki/File:Ride_on_the_Flight_Deck_-_GPN-2000-001083.jpg) | 53° | 0 of 3 | 0 of 3 | 0 of 3 |
| [Ride, STS-7, S07-31-1603](https://commons.wikimedia.org/wiki/File:STS-7_-_Sally_Ride%2C_first_American_woman_in_space%2C_during_STS-7_mission_%28s07-31-1603%29.jpg) | 55° | 0 of 3 | 0 of 3 | 1 of 3 |
| [Resnik, NASA on The Commons 17126382249](https://commons.wikimedia.org/wiki/File:Judy_Resnik_%2817126382249%29.jpg) | 12° | 1 of 3 | 3 of 3 | 3 of 3 |
| [Resnik, STS-41-D middeck, 1984](https://commons.wikimedia.org/wiki/File:View_of_Mission_Specialist_Judith_Resnik_on_the_middeck_-_Flickr_-_NASA_on_The_Commons.jpg) | 14° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Resnik, NASA Lewis visit, 1979, NARA 17472594](https://commons.wikimedia.org/wiki/File:JUDITH_RESNICK_-_LADY_ASTRONAUT_FOR_SPACE_SHUTTLE_-_DURING_VISIT_TO_NASA_LEWIS_RESEARCH_CENTER_-_NARA_-_17472594.jpg) | 21° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Resnik, NASA Lewis visit, 1979, NARA 17472561](https://commons.wikimedia.org/wiki/File:JUDITH_RESNICK_-_LADY_ASTRONAUT_FOR_SPACE_SHUTTLE_-_DURING_VISIT_TO_NASA_LEWIS_RESEARCH_CENTER_-_NARA_-_17472561.jpg) | 25° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Resnik, One Giant Step event, 1979, NARA 17474486](https://commons.wikimedia.org/wiki/File:CELEBRATION_OF_ONE_GIANT_STEP_._._._-_ASTRONAUT_JUDITH_A_RESNICK_-_NARA_-_17474486.jpg) | 32° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Resnik, NASA Lewis visit, 1979, NARA 17472562](https://commons.wikimedia.org/wiki/File:JUDITH_RESNICK_-_LADY_ASTRONAUT_FOR_SPACE_SHUTTLE_-_DURING_VISIT_TO_NASA_LEWIS_RESEARCH_CENTER_-_NARA_-_17472562.jpg) | 39° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Resnik, One Giant Step event, 1979, NARA 17474454](https://commons.wikimedia.org/wiki/File:CELEBRATION_OF_ONE_GIANT_STEP_._._._-_ASTRONAUT_JUDITH_A_RESNICK_-_NARA_-_17474454.jpg) | 44° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Resnik, NASA Lewis visit, 1979, NARA 17472560](https://commons.wikimedia.org/wiki/File:JUDITH_RESNICK_-_LADY_ASTRONAUT_FOR_SPACE_SHUTTLE_-_DURING_VISIT_TO_NASA_LEWIS_RESEARCH_CENTER_-_NARA_-_17472560.jpg) | 45° | 3 of 3 | 3 of 3 | 3 of 3 |
| [Resnik, NASA Lewis visit, 1979, NARA 17472590](https://commons.wikimedia.org/wiki/File:JUDITH_RESNICK_-_LADY_ASTRONAUT_FOR_SPACE_SHUTTLE_-_DURING_VISIT_TO_NASA_LEWIS_RESEARCH_CENTER_-_NARA_-_17472590.jpg) | 47° | 1 of 3 | 2 of 3 | 3 of 3 |
| [Resnik, NASA Lewis visit, 1979, NARA 17472589](https://commons.wikimedia.org/wiki/File:JUDITH_RESNICK_-_LADY_ASTRONAUT_FOR_SPACE_SHUTTLE_-_DURING_VISIT_TO_NASA_LEWIS_RESEARCH_CENTER_-_NARA_-_17472589.jpg) | 65° | 0 of 3 | 0 of 3 | 0 of 3 |

## Limits

- **M7 tries one fix on one model:** one generator, one amount of added photos (about 10 per
  person) and only IResNet-18 ArcFace.
- **Head turn is 6DRepNet's reading:** it underestimates large turns (a profile, truly about 90°,
  reads as about 61°), and some readings are wrong. A photo mirrored left to right should read the
  same turn in the opposite direction. For 88 of the 9,492 scored val photos, the mirror's reading
  is more than 10° from that. With the same-person pairs that contain one of these photos left
  out, each arm's difference from the baseline in FNMR at turn differences of 40° or more moves by
  at most 0.2 percentage points on val ([Mirror check](../predictions.md#mirror-check-after-test)).

## Method

- **M7:** head turn from 6DRepNet's released weights (MIT licence); sharpness is the variance of
  the Laplacian over the face, brightness its mean grey level. A generated photo was kept only if
  6DRepNet read the intended turn and Vec2Face+'s own face model still matched it to the photo it
  was made from.
