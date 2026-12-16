# face_verif_gen

Face verification is deciding whether two photos show the same person. This project trains face
verification models from scratch, finds why some of them fail when almost no false matches are
allowed, and repairs them. It then uses generated photos to improve one model on turned heads, and
shrinks one to run in a web browser.

**[Try it with your webcam](https://olliedaly.github.io/face_verif_gen/)**. The model runs in your
browser, so the camera's pictures stay on your device. Starting it downloads 42 MB.

| Same person, 1979 and 1984 | Two different people |
|---|---|
| ![The web demo given two photos of Sally Ride. Cosine 0.750, and the answer is "same" at both thresholds.](docs/img/demo_same.png) | ![The web demo given a photo of Sally Ride and one of Judith Resnik. Cosine −0.017, and the answer is "different" at both thresholds.](docs/img/demo_different.png) |

> **Figure 1.** The web demo's answers for two pairs of faces. The cosine, from −1 to 1, says how
> alike the model finds photo 1 and photo 2. The two answers, "same" or "different", use a looser
> and a stricter threshold, which accept 1 in 1,000 and 1 in 10,000 pairs of different people. The
> column name, int8, is the model's 8-bit version. The faces are NASA portraits, used in place of a
> camera: Sally Ride in [1979](https://commons.wikimedia.org/wiki/File:Sally_Ride_1979.jpg) and
> [1984](<https://commons.wikimedia.org/wiki/File:Sally_Ride_(1984).jpg>), and Judith Resnik in
> [1978](https://commons.wikimedia.org/wiki/File:Judith_A._Resnik,_official_portrait.jpg).

## What the project does

A face verification model turns each photo into a list of numbers, its **embedding**, and measures
how similar two embeddings are by their cosine. If the cosine is above a threshold, the model accepts
the two photos as the same person. A stricter threshold accepts fewer pairs of different people, and
also rejects more pairs of the same person.

The project has four parts:

1. Train twelve models on [CASIA-WebFace](docs/casia_datasheet.md), a public dataset of about 490,000
   photos of 10,572 people, to find out why some models fail at strict thresholds.
2. Repair the failing models without retraining them.
3. Find the kind of photo pair the best repaired model most often gets wrong, and retrain it with
   generated photos of that kind.
4. Store a model's numbers as 8-bit integers, so that it is small and fast enough for a browser.

## Findings

| Question | Result |
|---|---|
| Why do some models fail at strict thresholds? | The training loss called ArcFace makes them give unreadable photos of different people very similar embeddings. This happened on both networks tested, and on neither with the softmax loss it was compared with. |
| Can they be repaired without retraining? | Yes. For the worst affected, with 1 in 100,000 different-person pairs accepted, the share of same-person pairs accepted rises from **1.7% to 54.7%**. |
| Do generated photos help where the model is weakest? | Partly. With 1 in 10,000 different-person pairs accepted, the share of same-person pairs rejected falls from **69.4% to 66.5%** where the two photos' head turns differ by 40° or more. |
| What does the 8-bit version cost? | It is **4 times smaller** and **more than twice as fast**. With 1 in 10,000 different-person pairs accepted, it rejects 34.6% of same-person pairs instead of 34.5%. |

Every result is measured on 1,000 test people whom no model saw in training. Settings were chosen
beforehand on 500 other people, the development set, also kept out of training.

### ArcFace loss at strict thresholds

A **loss** is the number that training lowers. Softmax loss trains the model to classify each training
photo by person. ArcFace loss does the same, but also requires each photo to lie closer to its own
person than to anyone else by a set margin. Figure 2 compares the two on the same network, IResNet-18,
trained from scratch.

![Share of same-person pairs accepted as the threshold gets stricter. With ArcFace loss it falls from 74% at 1 in 1,000 different-person pairs accepted to under 1% at 1 in 100,000. With softmax loss it falls from 70% to 44%, and with ArcFace loss and cohort normalisation from 75% to 55%.](docs/img/strict_thresholds.png)

> **Figure 2.** The share of same-person pairs a model accepts, where higher is better. The
> threshold gets stricter from left to right, from accepting 1 in 100 different-person pairs to 1 in
> 1,000,000. Each model was trained three times from different random starting points, and each line
> is one of those runs. The green lines are the same ArcFace models scored with cohort
> normalisation, explained under [Repairs without retraining](#repairs-without-retraining).

With ArcFace loss, the model accepts more same-person pairs than with softmax loss when 1 in 1,000
different-person pairs is accepted, and almost none when 1 in 100,000 is.

The failure comes from photos too poor to recognise anyone in, such as blurred, tiny or half-covered
ones. The ArcFace model gives these photos similar embeddings whoever they show. Pairs of them score
so high that a threshold strict enough to reject them also rejects nearly every same-person pair.

To find these photos, 9,072 training photos were ruined on purpose, by blurring, shrinking or half
covering them. A photo counts as **unreadable** to a model if its embedding is close to the average of
the model's embeddings of the ruined photos. The cutoff was set so that 1% of the development photos
count. Of the 18,814 test photos, 197 are unreadable to the ArcFace model in Figure 3, and 280 to the
softmax model.

![Distribution of cosines for three kinds of pair. With ArcFace loss, pairs of unreadable photos of different people score higher than most same-person pairs, and the threshold is 0.87. With softmax loss they score close to other different-person pairs, and the threshold is 0.55.](docs/img/unreadable_pairs.png)

> **Figure 3.** The cosines of three kinds of test pair, for one run with each loss. A curve is high
> where many pairs of its kind have that cosine, and pairs further right look more alike to the
> model. Pairs to the right of the dashed line are accepted. The line is the threshold that accepts
> 1 in 100,000 different-person pairs, so ideally the purple curve lies to its right and the other
> two to its left. All curves are drawn at the same height, which hides how few red pairs there are:
> with ArcFace loss, 19,260 of the 177 million different-person pairs.

With ArcFace loss, the red curve reaches further right than the purple one and pushes the threshold up to
0.87. The pairs the ArcFace models wrongly accept at this threshold involve only about 100 test photos,
all of them unreadable.

ArcFace loss causes this failure, not the network or its pretraining. Two networks were tested:
IResNet-18, trained from scratch, and DINOv2, pretrained on 142 million images, where
[an earlier project](https://github.com/olliedaly/i_use_arc_btw) first found the failure. Both fail this
way with ArcFace loss, DINOv2 less severely, and neither does with softmax loss.

The reason is ArcFace's margin. Training learns one vector for each training person, and lowers the loss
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
it meets its users. Figures 2 to 4 set them on the test people, so their values differ slightly.

Cohort normalisation gives each pair a score: how many standard deviations its cosine lies above the
average of each photo's 300 closest matches among the training photos.

![Distribution of scores after cohort normalisation for the same three kinds of pair. With ArcFace loss, pairs of unreadable photos of different people now score about 1, below the threshold of 5.4, which accepts 55% of same-person pairs. With softmax loss the threshold is 5.1 and accepts 47%.](docs/img/unreadable_pairs_normalised.png)

> **Figure 4.** The pairs of Figure 3 after cohort normalisation, with the score in place of the
> cosine. It reads the same way: pairs to the right of the dashed line are accepted, and the line is
> again the threshold that accepts 1 in 100,000 different-person pairs.

An unreadable photo also matches many training photos of strangers closely, so its high cosine with
another unreadable photo no longer stands out. With ArcFace loss, the red pairs move from above most
same-person pairs to scores of at most 1.7, well below the threshold of 5.4.

[Both methods in detail](docs/comparison.md#two-fixes)

### Turned heads and generated photos

Same-person pairs were grouped by how much the head turn differs between the two photos, and by the
photos' sharpness and brightness. On the development set, IResNet-18 ArcFace with cohort normalisation
did worst where the head turns differ by 40° or more.

[Vec2Face+](https://github.com/HaiyuWu/Vec2Face_plus), a model that generates new photos of a person
from an existing one, made about 10 photos of each training person with the head turned. The model was
trained again with these photos added, and compared on test with the one trained without them. Both use
cohort normalisation.

![Left: the share of same-person pairs rejected, without and with generated turned heads, by difference in head turn. It falls from 24.5% to 24.2% under 10°, 32.1% to 31.6% at 10° to 20°, 40.4% to 39.7% at 20° to 30°, 51.3% to 50.0% at 30° to 40°, and 69.4% to 66.5% at 40° or more. Right: the change at 40° or more is −2.8 points with generated turned heads, −0.1 with generated heads facing the camera, and +3.5 with real turned photos repeated.](docs/img/turned_heads.png)

> **Figure 5.** The share of same-person test pairs that IResNet-18 ArcFace rejects, where lower is
> better. Left: the model trained without added photos against the one trained with generated turned
> heads, for pairs grouped by the difference in head turn between their two photos. Right: the
> change at 40° or more for each kind of photo added to training, where below 0 is an improvement.
> Dots and bars are the mean of three runs, and vertical lines are 95% intervals. The threshold
> accepts 1 in 10,000 different-person pairs.

With the generated turned heads, the model rejects fewer same-person pairs in every group. The gain is
largest at 40° or more, 2.8 points. Adding the same number of generated photos facing the camera changes
that group by 0.1 points, so its gain comes from the turned heads. Repeating real photos of turned heads
raises it by 3.5 points.

Pairs with a difference of 40° or more are still rejected about twice as often as same-person pairs
overall, 66.5% against 33.8%.

The test photos can't be published, so Figure 6 makes the same comparison on public-domain NASA photos of
Sally Ride and Judith Resnik.

![Two rows of photos, one for each astronaut, in order of head turn, with the decisions of three runs under each. Without and with generated turned heads, the runs accept nearly every photo with the head turned up to 45° and reject most photos turned further. With them, one more run accepts the photo of Ride turned 55°, and one more the photo of Resnik turned 47°.](docs/img/nasa_photos.jpg)

> **Figure 6.** Each photo compared with the portrait of the same astronaut on the left, in order of
> how far the head is turned. Each circle is the decision of one of three training runs: filled if
> it accepts the two photos as the same person, which is correct, and open if it rejects them. The
> upper row of circles is IResNet-18 ArcFace trained without added photos, and the lower row is
> trained with generated turned heads. Both use cohort normalisation, and the threshold accepts 1 in
> 10,000 different-person pairs, as in Figure 5.

With the generated turned heads, two more decisions are correct, for the photos turned 55° and 47°, and none
is lost. Over all 100 same-person pairs of these photos, the three runs accept 80, 79 and 79 without the
added photos, and 78, 81 and 82 with them, one more on average. These photos illustrate the gain but are too
few to measure it: at a threshold that accepts 1 in 100,000 different-person pairs, the average falls by
two. Figure 5 measures it, on 169,946 test pairs.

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
| Same-person pairs rejected, with 1 in 10,000 different-person pairs accepted | 34.5% | +0.44&nbsp;points | **+0.18&nbsp;points** |

To find what causes the loss of accuracy, each operation was rounded on its own. One of them, the
normalisation step at the start of the network's first block, changed the embeddings more than 5 times
as much as any other. It reads 64 channels, each a 112 × 112 grid of values computed from the photo.
With every operation at 8 bits, one of them, channel 34, causes about 80% of this step's rounding error,
measured on one of the three training runs.

![Channel 34 for one photo. In 32 bits it shows the face. In 8 bits it is blank, because every value is rounded to 0. In 16 bits it shows the face again.](docs/img/channel_rounding.png)

> **Figure 7.** Channel 34 for the photo on the left. Each blue square is the channel's 112 × 112
> grid, one value per pixel: white is 0 and darker blue is higher, on one scale for all three
> squares. The channel's values are higher where the photo is darker, so the face is visible in it.
> The first blue square shows the values as computed, the second after rounding to 8 bits, where
> every value becomes 0 and the face is lost, and the third after rounding to 16 bits.

In 8 bits, all 64 channels share one set of 256 evenly spaced levels. Some channels reach ±20, so the
levels are 0.154 apart. Channel 34's values lie between 0.025 and 0.065, closer to 0 than to the next
level, so every one is stored as 0. The normalisation step then multiplies the channel by 65, which
turns an average error of 0.046 into 3.0.

Keeping this one input at 16 bits puts the levels 0.0006 apart, so channel 34 keeps its values, and
removes about 60% of the added rejections. The web demo runs this fixed version. It uses the unsure rule,
because cohort normalisation would mean publishing the face embeddings of 18,144 CASIA-WebFace photos. On
test, with 1 in 10,000 different-person pairs accepted, the demo's model accepts 64.4% of same-person pairs
with the unsure rule and 65.3% with cohort normalisation.

[Channel 34 in full, and the fixes compared](docs/quantisation.md#channel-34)

## Limits

- Every model is trained and tested on one dataset, in which an estimated 9% to 13% of photos are
  filed under the wrong person.
- Accuracy for different groups of people hasn't been measured, because the dataset has no labels for
  it. An estimated 84.5% of its photos show Caucasian people, and others have measured lower accuracy
  on other groups with models trained on it ([datasheet](docs/casia_datasheet.md#demographic-skew)).
- DINOv2 and IResNet-18 were trained with different recipes, so differences between the two networks
  may not come from the networks themselves.
- The explanation of how ArcFace's margin causes the failure comes from the loss's formula and the
  measured angles. No experiment isolates the margin, for example by training without it.
- The generated photos were tested with one generator, one number of photos and one model.
- The 8-bit model was timed on one desktop CPU, a Ryzen 5 7600, not on a phone.
- The training photos and the demo's face detector are licensed for non-commercial research only.

Each page below lists the limits of its own experiments.

## More detail

| Page | Contents |
|---|---|
| [docs/comparison.md](docs/comparison.md) | The twelve models: both losses defined, all results, why ArcFace loss has this effect, training recipes |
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
