# face_verif_gen

This project trains face verification models, which decide whether two photos show the same person, then
measures and reduces the errors they make at strict thresholds. IResNet-18, trained from scratch with
ArcFace loss, averages 93.1% on five standard benchmarks, close to the 92.8% of
[AdaFace's published IResNet-18](https://github.com/mk-minchul/AdaFace), trained on the same dataset.
At a threshold that accepts 1 in 100,000 pairs of different people, it accepts **1.7%** of same-person
pairs (its TAR at FAR 10⁻⁵), because it gives unreadable photos, such as blurred or half-covered ones,
similar embeddings whoever they show. Cohort normalisation, which needs no retraining, raises this to
**54.7%**.

![webcam.py playing a video of NASA astronauts in place of the camera. Reid Wiseman is kept as photo 1 and again a few seconds later as photo 2: cosine 0.75, "same" from both models. Then Doug Wheelock is kept as photo 2: cosine 0.22, "different" from both. Embedding a face takes about 40 ms with the 32-bit model and 17 ms with the 8-bit model.](docs/img/webcam.gif)

> <sub>**Figure 1.** webcam.py comparing two faces with the 32-bit model (FP32) and its 8-bit version
> (INT8), offline, each on one CPU thread. A public-domain
> [NASA video](https://images.nasa.gov/details/Artemis%20Media%20Resource-Interview%20Soundbites)
> plays in place of the camera. Two moments of Reid Wiseman give a cosine of 0.75 and the answer
> "same"; Wiseman and Doug Wheelock give 0.22, "different". The answers use thresholds set to
> accept 1 in 1,000 and 1 in 10,000 pairs of different people.</sub>

**[Try it with your webcam](https://olliedaly.github.io/face_verif_gen/)**. It runs in your browser,
so the camera's pictures stay on your device.

Pairs of unreadable photos of different people score higher than most same-person pairs, so a threshold
that rejects them also rejects most same-person pairs. Cohort normalisation compares each photo with
18,144 training photos, and requires a higher cosine from photos that resemble many of them. Trained with
softmax loss instead, the same network accepts **45.0%** of same-person pairs at 1 in 100,000, and 46.8%
with cohort normalisation.

![Two pairs of NASA portraits with one model's answers. Left: Sally Ride in 1979 and in 1984, both clear. As trained, the cosine is 0.75, below the threshold of 0.81, so the pair is wrongly rejected. With cohort normalisation, the score is 14.0, above the threshold of 5.4, so it is correctly accepted. Right: Sally Ride and Judith Resnik, both blurred. As trained, the cosine is 0.86 and the pair is wrongly accepted. With cohort normalisation, the score is 1.4 and it is correctly rejected.](docs/img/blurred_pair.jpg)

> <sub>**Figure 2.** Two pairs of NASA portraits compared by IResNet-18 ArcFace, at the threshold that
> accepts 1 in 100,000 pairs of different people. All three training runs give these answers, and the
> scores are from one of them. With softmax loss, two of the three runs also accept the blurred pair as
> trained, and all three do with cohort normalisation. The portraits are of Ride in
> [1979](https://commons.wikimedia.org/wiki/File:Sally_Ride_1979.jpg) and
> [1984](<https://commons.wikimedia.org/wiki/File:Sally_Ride_(1984).jpg>), and Resnik in
> [1978](https://commons.wikimedia.org/wiki/File:Judith_A._Resnik,_official_portrait.jpg).</sub>

![Share of same-person pairs accepted as the threshold gets stricter. With ArcFace loss it falls from 74% at 1 in 1,000 different-person pairs accepted to under 1% at 1 in 100,000. With softmax loss it falls from 70% to 44%, and with ArcFace loss and cohort normalisation from 75% to 55%.](docs/img/strict_thresholds.png)

> <sub>**Figure 3.** The share of same-person test pairs IResNet-18 accepts as the threshold gets
> stricter, one line per training run, three per loss. The green lines are the ArcFace runs with
> cohort normalisation. Here each threshold is set on the test people, so at 1 in 100,000 the orange
> lines show under 1%. The text sets thresholds beforehand on other people, which gives 1.7%.</sub>

All four models trained here, two networks with each of the two losses, are less accurate for Asian,
Black and Indian people than for White men, at every threshold tested. With 1 in 10,000 pairs of
different people accepted in every group, the best model rejects **35%** of White men's same-person pairs
and **79%** of Asian women's. With one threshold for everyone, it accepts pairs of different Asian women
29 times as often as pairs of different White men. Photo quality doesn't explain the gap, and cohort
normalisation doesn't close it. The photos are from [BFW](https://arxiv.org/abs/2002.06483), a dataset of
800 people in eight groups of equal size.

With cohort normalisation, the ArcFace model did worst on pairs whose two photos' head turns differ by
40° or more, rejecting **69.4%** of them at 1 in 10,000. Retraining it with about 10 extra photos of
each person with the head turned, generated by
[Vec2Face+](https://github.com/HaiyuWu/Vec2Face_plus), lowered that to **66.5%**. The same number of
generated photos facing the camera changed it by 0.1 percentage points.

Stored as 8-bit integers instead of 32-bit floating-point numbers, the model is **4 times smaller**,
96.2 MB to 24.2 MB, and **2.2 times faster**, 41 ms to 18.4 ms a photo on one CPU thread. With every
operation in 8 bits, the share of same-person pairs it rejected at 1 in 10,000 rose from 34.5% to
34.9%, by 0.44 percentage points. Rounded alone, one operation's input changed the embeddings more
than 5 times as much as any other, and in one trained model a whole channel of it rounded to 0.
Keeping that input at 16 bits cut the rise to **0.18 percentage points**.

## Findings

Every result is measured on 1,000 test people whom no model saw in training, except the error rates by
demographic group, which use another dataset. Settings were chosen beforehand on 500 other people, the
development set, also kept out of training.

### ArcFace loss at strict thresholds

A **loss** is the number that training lowers. Softmax loss trains the model to classify each training
photo by person. ArcFace loss does the same, but also requires each photo to lie closer to its own
person than to anyone else by a set margin. In Figure 3, IResNet-18, trained from scratch, accepts
more same-person pairs with ArcFace loss than with softmax loss when 1 in 1,000 different-person
pairs is accepted, and almost none when 1 in 100,000 is.

To find the unreadable photos, 9,072 training photos were ruined on purpose, by blurring, shrinking or half
covering them. A photo counts as **unreadable** to a model if its embedding is close to the average of
the model's embeddings of the ruined photos. The cutoff was set so that 1% of the development photos
count. Of the 18,814 test photos, 197 are unreadable to the ArcFace model in Figure 4, and 280 to the
softmax model.

![Distribution of cosines for three kinds of pair. With ArcFace loss, pairs of unreadable photos of different people score higher than most same-person pairs, and the threshold is 0.87. With softmax loss they score close to other different-person pairs, and the threshold is 0.55.](docs/img/unreadable_pairs.png)

> <sub>**Figure 4.** The cosines of three kinds of test pair, for one run with each loss. A curve is high
> where many pairs of its kind have that cosine, and pairs further right look more alike to the
> model. Pairs to the right of the dashed line are accepted. The line is the threshold that accepts
> 1 in 100,000 different-person pairs, so ideally the purple curve lies to its right and the other
> two to its left. All curves are drawn at the same height, which hides how few red pairs there are:
> with ArcFace loss, 19,260 of the 177 million different-person pairs.</sub>

With ArcFace loss, the red curve reaches further right than the purple one and pushes the threshold up to
0.87. The pairs the ArcFace models wrongly accept at this threshold involve only about 100 test photos,
all of them unreadable.

In these tests the failure follows the loss, not the network or its pretraining. Two networks were tested:
IResNet-18, trained from scratch, and DINOv2, pretrained on 142 million images, where
[an earlier project](https://github.com/olliedaly/i_use_arc_btw) first found the failure. Both fail this
way with ArcFace loss, DINOv2 less severely, and neither does with softmax loss.

ArcFace's margin can explain this. Training learns one vector for each training person, and lowers the loss
by turning a photo's embedding towards its own person's vector. ArcFace loss adds 28.6° to the angle
between the two. Because of this, once a photo is more than 75.7° from every person's vector, moving away
from all of them at once also lowers the loss, as the other people's scores fall faster than the photo's
own. An unreadable photo doesn't show which vector to move towards, so moving away is what the model can
learn for it. The direction away from everyone is the same whoever is in the photo, so unreadable photos
of different people end up together. Softmax loss has no margin, and moving away from everyone doesn't
lower it.

The measured angles fit this. In one ArcFace run, the ruined training photos lie at a median of 89° from
their own person's vector, against 39° for the same photos before they were ruined.

[Full comparison of the twelve models](docs/comparison.md), and
[the derivation of the 75.7°](docs/comparison.md#arcface-vs-softmax-loss)

### Repairs without retraining

Two methods were tested. Both change how a pair's cosine becomes a decision, and leave the model as it
is.

- The **unsure rule** ([Deng et al., 2023](https://openaccess.thecvf.com/content/WACV2023/papers/Deng_Harnessing_Unrecognizable_Faces_for_Improving_Face_Recognition_WACV_2023_paper.pdf))
  rejects every pair that contains an unreadable photo, as defined above.
- **Cohort normalisation**, a method from voice verification, first compares each photo with 18,144 training
  photos. A photo that resembles many strangers needs a higher cosine to be accepted.

| Same-person pairs accepted, with 1 in 100,000 different-person pairs accepted | As trained | Unsure rule | Cohort normalisation |
|---|---|---|---|
| IResNet-18, softmax loss | 45.0% | 44.4% | 46.8% |
| IResNet-18, ArcFace loss | 1.7% | 52.8% | **54.7%** |
| DINOv2, softmax loss | 34.3% | 34.2% | 35.2% |
| DINOv2, ArcFace loss | 38.3% | 46.9% | 48.0% |

Once repaired, the ArcFace models accept more same-person pairs than the softmax models on both
networks. The table's thresholds were set on the development set, as a deployed system's are set before
it meets its users. Figures 3 to 5 set them on the test people, so their values differ slightly.

Cohort normalisation gives each pair a score: how many standard deviations its cosine lies above the
average of each photo's 300 closest matches among the training photos.

![Distribution of scores after cohort normalisation for the same three kinds of pair. With ArcFace loss, pairs of unreadable photos of different people now score about 1, below the threshold of 5.4, which accepts 55% of same-person pairs. With softmax loss the threshold is 5.1 and accepts 47%.](docs/img/unreadable_pairs_normalised.png)

> <sub>**Figure 5.** The pairs of Figure 4 after cohort normalisation, with the score in place of the
> cosine. It reads the same way: pairs to the right of the dashed line are accepted, and the line is
> again the threshold that accepts 1 in 100,000 different-person pairs.</sub>

An unreadable photo also matches many training photos of strangers closely, so its high cosine with
another unreadable photo no longer stands out. With ArcFace loss, the red pairs move from above most
same-person pairs to scores of at most 1.7, well below the threshold of 5.4.

Figure 2 shows one pair of blurred photos. To measure how often such pairs are accepted, every photo in
the development set was blurred by the same amount. The thresholds stayed as set on the clear photos,
where they accept 0.001% of different-person pairs. With the photos blurred, the ArcFace models accept
46% of these pairs as trained and 0.08% with cohort normalisation. The softmax models accept 3% as
trained and 9% with cohort normalisation ([results of each run](docs/comparison.md#both-photos-blurred)).

[Both methods in detail](docs/comparison.md#two-fixes)

### Error rates by demographic group

[BFW](https://arxiv.org/abs/2002.06483) has 25 photos of each of 800 people, 100 people in each of eight
groups named by its authors. Every pair of photos within a group was scored. People who are also in the
training dataset were left out, and so were photos that may be filed under the wrong person.

To compare the groups by one number, each group was given a threshold of its own, at which 1 in 10,000 of
its different-person pairs are accepted. The table shows the share of same-person pairs then rejected by
IResNet-18 ArcFace with cohort normalisation, which rejects the fewest of the four models in every group.

A deployed system has one threshold for everyone. The last column uses one, set to accept 1 in 10,000
different-person pairs of the development set. Those pairs are of any two people, while BFW's are always
of two people from one group, so each rate is compared with White men's and not with 1 in 10,000. The
shares of the training photos are estimates.

| Group | Share of training photos | Same-person pairs rejected, with a threshold for each group | Different-person pairs accepted, with one threshold for all groups |
|---|---|---|---|
| White&nbsp;men | 45.0% | 34.8% | 1 in 1,229 |
| White&nbsp;women | 37.8% | 42.2% | no clear difference from White men's |
| Black&nbsp;men | 5.0% | 62.7% | 11 times as often as White men's |
| Black&nbsp;women | 3.9% | 54.0% | 4 times as often as White men's |
| Indian&nbsp;men | 2.3% | 45.8% | 8 times as often as White men's |
| Indian&nbsp;women | 3.3% | 58.2% | 37 times as often as White men's |
| Asian&nbsp;men | 1.3% | 61.7% | 11 times as often as White men's |
| Asian&nbsp;women | 1.3% | 78.7% | 29 times as often as White men's |

The six Asian, Black and Indian groups have more same-person pairs rejected than White men in all four
models, as trained and with cohort normalisation, whether 1 in 10, 100, 1,000 or 10,000 different-person
pairs are accepted. In each of these 192 comparisons, the 95% interval excludes no difference and all
three training runs agree, both with and without the photos that may be misfiled.

With one threshold for all groups, all four models also accept the six groups' different-person pairs
more often than White men's, by a factor of 3 to 119. That comparison, and the rule for what counts as a
difference, were written down before any model was scored on BFW. The comparison with a threshold for
each group was added after its results were seen.

Photo quality doesn't explain the gap. The comparisons were repeated with only the sharper half of the
photos, with only faces large enough not to need enlarging, and with only photos that another model
recognises. In 575 of these 576 cases, the group still has more pairs rejected than White men. Cohort
normalisation doesn't close the gap. Without it, the same model rejects 38.2% of White men's same-person
pairs and 82.1% of Asian women's.

The training photos may be part of the cause. An estimated 83% of them show White people, who have the
fewest pairs rejected. But the shares don't predict the order of the other six groups: more photos show
Black men than Indian men, and Black men have more pairs rejected. When [Wang et
al.](https://arxiv.org/abs/1812.00194) trained a model on as many people from each of four groups, the
gaps in accuracy shrank but didn't close.

[All four models, the 95% intervals, the estimate of the training photos and the web demo's
rates](docs/groups.md)

### Turned heads and generated photos

Same-person pairs were grouped by how much the head turn differs between the two photos, and by the
photos' sharpness and brightness. On the development set, IResNet-18 ArcFace with cohort normalisation
did worst where the head turns differ by 40° or more.

[Vec2Face+](https://github.com/HaiyuWu/Vec2Face_plus), a model that generates new photos of a person
from an existing one, made about 10 photos of each training person with the head turned. The model was
trained again with these photos added, and compared on test with the one trained without them. Both use
cohort normalisation.

![Left: the share of same-person pairs rejected, without and with generated turned heads, by difference in head turn. It falls from 24.5% to 24.2% under 10°, 32.1% to 31.6% at 10° to 20°, 40.4% to 39.7% at 20° to 30°, 51.3% to 50.0% at 30° to 40°, and 69.4% to 66.5% at 40° or more. Right: the change at 40° or more is −2.8 percentage points with generated turned heads, −0.1 with generated heads facing the camera, and +3.5 with real turned photos repeated.](docs/img/turned_heads.png)

> <sub>**Figure 6.** The share of same-person test pairs that IResNet-18 ArcFace rejects, where lower is
> better. Left: the model trained without added photos against the one trained with generated turned
> heads, for pairs grouped by the difference in head turn between their two photos. Right: the
> change at 40° or more for each kind of photo added to training, where below 0 is an improvement.
> Dots and bars are the mean of three runs, and vertical lines are 95% intervals. The threshold
> accepts 1 in 10,000 different-person pairs.</sub>

With the generated turned heads, the model rejects fewer same-person pairs in every group. The gain is
largest at 40° or more, 2.8 percentage points. Adding the same number of generated photos facing the
camera changes that group by 0.1 percentage points, so its gain comes from the turned heads. Repeating
real photos of turned heads raises it by 3.5 percentage points.

Pairs with a difference of 40° or more are still rejected about twice as often as same-person pairs
overall, 66.5% against 33.8%.

The test photos can't be published, so Figure 7 makes the same comparison on public-domain NASA photos of
Sally Ride and Judith Resnik.

![Two rows of photos, one for each astronaut, in order of head turn, with the decisions of three runs under each. Without and with generated turned heads, the runs accept nearly every photo with the head turned up to 45° and reject most photos turned further. With them, one more run accepts the photo of Ride turned 55°, and one more the photo of Resnik turned 47°.](docs/img/nasa_photos.jpg)

> <sub>**Figure 7.** Each photo compared with the portrait of the same astronaut on the left, in order of
> how far the head is turned. Each circle is the decision of one of three training runs: filled if
> it accepts the two photos as the same person, which is correct, and open if it rejects them. The
> upper row of circles is IResNet-18 ArcFace trained without added photos, and the lower row is
> trained with generated turned heads. Both use cohort normalisation, and the threshold accepts 1 in
> 10,000 different-person pairs, as in Figure 6.</sub>

With the generated turned heads, two more decisions are correct, for the photos turned 55° and 47°, and none
is lost. Over all 100 same-person pairs of these photos, the three runs accept 80, 79 and 79 without the
added photos, and 78, 81 and 82 with them, one more on average. These photos illustrate the gain but are too
few to measure it: at a threshold that accepts 1 in 100,000 different-person pairs, the average falls by
two. Figure 6 measures it, on 169,946 test pairs.

[How the weakness was found and the photos were made](docs/turned_heads.md), and
[the NASA photos' sources and counts](docs/turned_heads.md#nasa-photos)

### The 8-bit model

IResNet-18 ArcFace stores its numbers in 32 bits. Rounding them to 8-bit integers makes it smaller and
faster, and slightly less accurate. The 8-bit model is made from the one trained on real photos alone,
and scored with cohort normalisation.

| | 32-bit | 8-bit | 8-bit, one input at 16 bits |
|---|---|---|---|
| File size | 96.2&nbsp;MB | 24.3&nbsp;MB | **24.2&nbsp;MB** |
| Time per photo, one CPU thread | 41&nbsp;ms | 17.9&nbsp;ms | **18.4&nbsp;ms** |
| Same-person pairs rejected, with 1 in 10,000 different-person pairs accepted | 34.5% | +0.44 percentage points | **+0.18 percentage points** |

To find what causes the loss of accuracy, each operation was rounded on its own. One of them, the
normalisation step at the start of the network's first block, changed the embeddings more than 5 times
as much as any other. It reads 64 channels, each a 112 × 112 grid of values computed from the photo.
With every operation at 8 bits, one of them, channel 34, causes about 80% of this step's rounding error,
measured on one of the three training runs.

![Channel 34 for one photo. In 32 bits it shows the face. In 8 bits it is blank, because every value is rounded to 0. In 16 bits it shows the face again.](docs/img/channel_rounding.png)

> <sub>**Figure 8.** Channel 34 for the photo on the left. Each blue square is the channel's 112 × 112
> grid, one value per pixel: white is 0 and darker blue is higher, on one scale for all three
> squares. The channel's values are higher where the photo is darker, so the face is visible in it.
> The first blue square shows the values as computed, the second after rounding to 8 bits, where
> every value becomes 0 and the face is lost, and the third after rounding to 16 bits.</sub>

In 8 bits, all 64 channels share one set of 256 evenly spaced levels. Some channels reach ±20, so the
levels are 0.154 apart. Channel 34's values lie between 0.025 and 0.065, closer to 0 than to the next
level, so every one is stored as 0. The normalisation step then multiplies the channel by 65, which
turns an average error of 0.046 into 3.0.

Keeping this one input at 16 bits puts the levels 0.0006 apart, so channel 34 keeps its values, and
removes about 60% of the added rejections. The web demo and webcam.py in Figure 1 run this fixed
version. Both use the unsure rule, because cohort normalisation in the web demo would mean publishing
the face embeddings of 18,144 CASIA-WebFace photos. On test, with 1 in 10,000 different-person pairs
accepted, this model accepts 64.4% of same-person pairs with the unsure rule and 65.3% with cohort
normalisation.

| Same person, 1979 and 1984 | Two different people |
|---|---|
| ![The web demo given two photos of Sally Ride. Cosine 0.750, and the answer is "same" at both thresholds.](docs/img/demo_same.png) | ![The web demo given a photo of Sally Ride and one of Judith Resnik. Cosine −0.017, and the answer is "different" at both thresholds.](docs/img/demo_different.png) |

> <sub>**Figure 9.** The web demo's answers for two pairs of faces. The cosine, from −1 to 1, says how
> alike the model finds photo 1 and photo 2. The two answers, "same" or "different", use a looser
> and a stricter threshold, set to accept 1 in 1,000 and 1 in 10,000 pairs of different people. The
> column name, int8, is the model's 8-bit version. The faces are NASA portraits, used in place of a
> camera: Sally Ride in [1979](https://commons.wikimedia.org/wiki/File:Sally_Ride_1979.jpg) and
> [1984](<https://commons.wikimedia.org/wiki/File:Sally_Ride_(1984).jpg>), and Judith Resnik in
> [1978](https://commons.wikimedia.org/wiki/File:Judith_A._Resnik,_official_portrait.jpg).</sub>

[Channel 34 in full, and the fixes compared](docs/quantisation.md#channel-34)

## Limits

- Every model is trained on one dataset, which the 1,000 test people also come from. An estimated 9% to
  13% of its photos are filed under the wrong person.
- The test on demographic groups doesn't show why the error rates differ. An estimated 83% of the
  training photos show White people ([how](docs/groups.md#groups-in-the-training-photos)), but no model
  was trained on equal numbers of photos from each group to compare with. With 85 to 100 people in each
  group, the rates are also uncertain. The 95% interval for Asian women's 29 times is 17 to 52.
- DINOv2 and IResNet-18 were trained with different recipes, so differences between the two networks
  may not come from the networks themselves.
- The explanation of how ArcFace's margin causes the failure comes from the loss's formula and the
  measured angles. No experiment isolates the margin, for example by training without it.
- InsightFace's public MobileFaceNet, trained on about 600,000 people with a loss that also has a margin,
  doesn't fail this way. Of the different-person pairs it accepts at 1 in 100,000 on the development set,
  2% contain a photo it finds unreadable, against 100% for the ArcFace models here. Its network,
  training photos and loss settings all differ from theirs, so this doesn't show which difference
  matters ([details](docs/comparison.md#a-public-model-trained-on-more-people)).
- The generated photos were tested with one generator, one number of photos and one model.
- The 8-bit model was timed on one desktop CPU, a Ryzen 5 7600, not on a phone.

Each page below lists the limits of its own experiments.

## More detail

| Page | Contents |
|---|---|
| [docs/comparison.md](docs/comparison.md) | The twelve models: both losses defined, all results, why ArcFace loss has this effect, training recipes |
| [docs/groups.md](docs/groups.md) | Error rates for eight demographic groups: all four models, photo quality, the groups in the training photos, the web demo |
| [docs/turned_heads.md](docs/turned_heads.md) | Finding the weakness, making the photos, results for each way of retraining |
| [docs/quantisation.md](docs/quantisation.md) | The 8-bit model: the most sensitive operation, the fixes tried, accuracy, size and speed |
| [predictions.md](predictions.md) | What I expected, written before training, and a log of every change of plan |
| [docs/casia_datasheet.md](docs/casia_datasheet.md) | The dataset: source, licence and known problems |
| [docs/rerun.md](docs/rerun.md) | The commands that reproduce every result, and the hardware used |

## Setup

```bash
uv sync
uv run python -m face_verif_gen.prepare_data   # downloads CASIA-WebFace and splits it by person
bash scripts/webcam.sh                         # the webcam check, offline, once the models are built
```

[docs/rerun.md](docs/rerun.md) has the commands for training, testing and building the 8-bit models.

## Licence

The code is available under the [MIT licence](LICENSE). The training photos, the face detector and the
models trained here are for non-commercial research only.
