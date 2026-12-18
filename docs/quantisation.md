# Quantisation to 8-bit integers

IResNet-18 ArcFace is a face verification network trained from scratch with ArcFace loss
([comparison.md](comparison.md)), in three copies, or seeds, that differ only in their random
starting point. **FAR** (false accept rate) is the share of different-person pairs a model accepts,
and **FNMR** (false non-match rate) the share of same-person pairs it rejects. **TAR** (true accept
rate) is 1 − FNMR. Settings are chosen on **val**, 500 people, and results come from **test**, 1,000
others. No model saw either group in training. [Cohort normalisation and the unsure
rule](comparison.md#two-fixes) are two ways of turning a pair's similarity into a decision that
allow for photos too poor to recognise anyone in.

M8, the last of the project's eight milestones, asks how much verification worsens when IResNet-18
ArcFace is made smaller and faster for devices such as phones, without retraining it. As trained, the model stores its weights, and the
values passed from one operation to the next, its **activations**, as 32-bit floating-point
numbers (**fp32**). **Int8 quantisation** stores each as an 8-bit integer, which picks one of 256
evenly spaced levels a fixed **step** apart: a value is rounded to the nearest level, and a value
beyond the outermost levels is clipped to them. The file is then a quarter of the size, and a processor with 8-bit
integer instructions computes with it faster.

Each of the three IResNet-18 ArcFace seeds was exported to ONNX, a standard file format for models,
then quantised and run with ONNX Runtime 1.32, Microsoft's library for running ONNX files, on a
Ryzen 5 7600 CPU. Activations come in **channels**, one grid of values per feature an operation
computes. Each output channel of a weight has its own step. Each activation has one step for all
its channels, set so that its range covers all but the lowest and highest 0.001% of the values it
took on 1,024 training photos. Models are scored with cohort normalisation, and each
version's thresholds are set on its own val scores.

IResNet-18 starts with a convolution and a PReLU, the **stem**, followed by eight **residual
blocks**, body.0 to body.7. Each block passes its input through BatchNorms and convolutions and
adds the result to the input, which reaches the addition along the block's **shortcut**. A
**BatchNorm** subtracts a fixed mean from each channel and multiplies it by a fixed factor: a
learned scale divided by the channel's standard deviation in training, so a channel that barely
varied gets a large factor. A **PReLU** keeps positive values and multiplies negative ones by a
slope learned for each channel. An operation is named by its place, such as body.0.bn1, the first
BatchNorm of the first block.

## The most sensitive operation

Quantising every operation makes the file 4.0 times smaller, 96.2 MB to 24.3 MB, and embedding
one photo on one CPU thread 2.3 times faster, 41.3 ms to 17.9 ms. On test, FNMR rises by 0.31
percentage points at FAR 1e-3, 0.44 at FAR 1e-4 and 0.61 at FAR 1e-5.

To find which operations cause the rise, each operation was quantised on its own, with every other
one left in fp32, and run on 512 training photos and on the same photos ruined as for the unsure
rule. **Movement** is 1 minus the cosine between a photo's fp32 embedding and its embedding from
the partly quantised model, averaged over photos and then seeds. With every operation quantised,
movement on clean photos is 5.2e-3. With only body.0.bn1 quantised it is 3.1e-3; the next largest,
from the stem's convolution alone, is 0.56e-3.

### Channel 34

body.0.bn1 reads the stem's output, of shape (N, 64, 112, 112) for N photos: 64 channels of 112 × 112
values. Storing a value x in 8 bits keeps the integer q = clamp(round(x / s), −128, 127), and reading
it back gives s × q. All 64 channels share one step s. The range set on the 1,024 training photos is
±19.6, so s = 2 × 19.6 / 255 = 0.154.

body.0.bn1 multiplies channel c by the factor f_c = γ_c / √(σ_c² + ε), where γ_c is its learned scale,
σ_c² the channel's variance in training and ε = 1e-5. An error e in channel c's input therefore becomes
f_c × e in its output.

In seed 0, with every operation quantised to 8 bits, channel 34 has these values on the 512 training
photos:

| Stage | Channel 34 |
|---|---|
| Before the PReLU | mean −0.77, standard deviation 0.10 |
| The PReLU's slope for negative values | −0.060 |
| The stem's output | mean 0.046, standard deviation 0.0061, lowest 0.025, highest 0.065 |
| Half an 8-bit step | 0.077 |
| Stored in 8 bits | 0 for all 6.4 million values |
| body.0.bn1's factor | 0.451 / √(0.00622² + 1e-5) = 64.6 |
| Mean error in body.0.bn1's output | 64.6 × (0 − 0.046) = −3.0 |

![Channel 34 of the stem's output for one photo, in 32, 8 and 16 bits](img/channel_rounding.png)

The photo is a NASA portrait of Sally Ride. Each blue square is the channel's 112 × 112 values, on one
scale: white is 0 and darker blue is higher. In 32 bits the channel still shows the face, with higher values
where the photo is darker. In 8 bits every value is 0, and body.0.bn1 gives the same output at every pixel.

![Left: channel 34's values on 512 photos all lie between the 8-bit level 0 and the halfway point to the next level. Right: the factor body.0.bn1 multiplies each channel by falls as the channel's standard deviation rises, and channel 34 has the smallest standard deviation and the largest factor.](img/channel_factors.png)

Dividing by the standard deviation gives the largest factors to the channels that vary least, and those
are the channels that a shared step stores worst. Across the 64 channels, the correlation between the
logarithms of the factor and of the standard deviation is −0.84 to −0.90, depending on the seed. In seed
0, channel 34 has the smallest standard deviation and the largest factor. It causes about 80% of the
squared error that rounding the stem's output adds to body.0.bn1's output, and the next channel 5%.
`channel_rounding.py` measures this for seed 0. In seeds 1 and 2 the errors vary from pixel to pixel.

## Fixes, compared on training photos

Two methods from [Nagel et al. (ICCV 2019)](https://arxiv.org/abs/1906.04721) were checked first
and not built. Cross-layer equalisation multiplies a channel by a factor before an operation and
divides by it after, so that the channel spans more steps. Here the stem's output reaches later
operations both through body.0.bn1 and along the shortcuts of body.0 and body.1, so the factor can
only be undone at body.2, and the ranges of the activations along the way allow channel 34 at most
1.6 times, which leaves it under half a step. Bias correction adds back each channel's average
rounding error. Simulated on body.0.bn1's output, it removes 88% of the squared error for seed 0
but only 14% and 18% for seeds 1 and 2, whose errors vary from pixel to pixel rather than shifting
a channel by a constant.

The fixes built were compared on the same 512 training photos, so the choice was made without
val. Storing an activation in 16 bits gives 65,536 levels over the same range, steps 256 times
finer, 0.0006 for the stem's output, and channel 34's values then spread over about 67 levels. The mean
squared error in body.0.bn1's output from rounding the stem's output falls from 0.17 to 0.00004. A BatchNorm that directly follows a convolution
is folded into that convolution's weights on export, so nine BatchNorms remain as separate
operations: body.0.bn1 to body.7.bn1 and the one before the final layer.

| Change from quantising every operation | Movement, clean | Movement, ruined |
|---|---|---|
| None | 5.2e-3 | 9.0e-3 |
| body.0.bn1 kept in fp32 | 2.2e-3 | 3.0e-3 |
| The nine separate BatchNorms kept in fp32 | 2.2e-3 | 3.3e-3 |
| body.0.bn1 reads its input as 16-bit integers | 2.2e-3 | 3.4e-3 |
| body.0.bn1 and body.0's shortcut read their input as 16-bit integers | 2.1e-3 | 4.1e-3 |

body.0's shortcut reads the same stem output as body.0.bn1. When only body.0.bn1 reads 16 bits,
the shortcut reads an 8-bit copy, so body.0.bn1 is the only operation whose input changes. When
the shortcut reads 16 bits too, ruined photos move more for two of the three seeds; the cause was
not found. Movement on ruined photos is noisy: a ruined photo has large flat areas whose values all
round the same way, and changing only the shortcut's step by 0.1% to 0.3% moves ruined movement by
up to 0.4e-3 for seeds 0 and 1 and 1.3e-3 for seed 2. The ruined movements in the second to fourth
rows differ from one another by less than that.

Keeping body.0.bn1 in fp32 and giving it a 16-bit input were both scored on val. They raised FNMR
by +0.13 and +0.15 percentage points at FAR 1e-3, +0.23 and +0.19 at FAR 1e-4, and +0.29 and +0.31 at FAR
1e-5. The 16-bit input was chosen before test was scored, because with it every operation reads
and writes integers. A processor that computes only with integers, as many phone neural
accelerators do, can then run the whole model; with body.0.bn1 in fp32 it would have to hand that
operation to another processor.

## Result on test

Each number is the mean of three seeds. The int8 columns give the change in FNMR from fp32, in
percentage points, with its 95% interval from resampling test people. Time is the median of 500 calls that
each embed one photo; each version was timed in its own session along with fp32.

| | fp32 | Every operation int8 | body.0.bn1 in fp32 | body.0.bn1 reads 16 bits |
|---|---|---|---|---|
| FNMR at FAR 1e-3 | 24.9% | +0.31 (+0.26 to +0.35) | +0.13 (+0.10 to +0.16) | **+0.12** (+0.09 to +0.14) |
| FNMR at FAR 1e-4 | 34.5% | +0.44 (+0.40 to +0.49) | +0.20 (+0.17 to +0.24) | **+0.18** (+0.14 to +0.22) |
| FNMR at FAR 1e-5 | 45.3% | +0.61 (+0.55 to +0.65) | +0.36 (+0.32 to +0.40) | +0.37 (+0.33 to +0.41) |
| File size | 96.2 MB | 24.3 MB | 24.3 MB | 24.2 MB |
| Time per photo, 1 thread | 41.1 to 41.6 ms | 17.9 ms | 17.5 ms | 18.4 ms |
| Time per photo, 6 threads | 8.9 to 9.0 ms | 5.8 ms | 5.5 ms | 5.9 ms |

- The 16-bit input cuts the rise in FNMR from quantising every operation by about 60% at FAR 1e-3
  and 1e-4, and by 40% at FAR 1e-5. It matches keeping body.0.bn1 in fp32 within the intervals.
- A threshold set on the fp32 model also suits the int8 ones: on val, fp32's thresholds give the
  16-bit version 0.99 to 1.03 times the target FAR at the three FARs, averaged over seeds.
- The median cosine between a test photo's fp32 and 16-bit-version embeddings is 0.998. The lowest
  of the 18,814 test photos is 0.928, against 0.909 with every operation int8.
- On the five benchmarks, every version is within 0.25 percentage points of fp32's accuracy.
- Without cohort normalisation, quantisation costs more: TAR at FAR 1e-4 on test falls from 54.3%
  to 50.3% with every operation int8, and to 52.1% with the 16-bit input. Without a fix, that
  threshold is set by pairs of unreadable photos. On val, 75% to 86% of the different-person pairs
  above it are pairs among the 95 photos the unsure rule flags, and quantising every operation
  moves those photos closer together, raising the median cosine between them by 0.03 to 0.06.

`webcam.py` runs the whole pipeline on a webcam. InsightFace's SCRFD-500M detector finds the face
and five points on it, the face is aligned to where the detector puts those points on aligned
training photos, and the fp32 and 16-bit-version models each compare two captured faces at their
own val thresholds, with the unsure rule. `scripts/webcam.sh` runs it with no network access, and
it writes nothing to disk.

The [web demo](https://olliedaly.github.io/face_verif_gen/) runs the same steps in JavaScript, with
ONNX Runtime Web 1.31 on one CPU thread. It starts with the 16-bit version, which it calls int8, and
adds the fp32 model on request. `demo_page.py` builds it. The model files are in the GitHub release
`demo-models-v1`, for non-commercial research only.

M8 made no predictions. The fixes were compared on training photos, and the version
reported as final, with body.0.bn1's input at 16 bits, was chosen on val before test was scored.

## Limits

- **M8 ran on one desktop CPU:** the times are for a Ryzen 5 7600, whose 8-bit integer
  instructions (AVX-512 VNNI) ONNX Runtime uses; a phone processor or neural accelerator gives
  other times. ONNX Runtime computes BatchNorm in floating point on this CPU in every version, so
  the 16-bit version's advantage, that a processor computing only with integers could run all of
  it, is untested. Quantisation-aware training, which simulates the rounding while training, was
  not tried.

## Method

- **M8:** each ONNX export matched PyTorch to within 3.3e-6 on 256 other training photos. Static
  post-training quantisation in ONNX Runtime 1.32: each quantised operation's inputs and output
  pass through quantise and dequantise steps, weights and activations are signed 8-bit, and each
  activation's range leaves out the lowest and highest 0.001% of its values on 1,024 training
  photos, which on training photos moved embeddings less than ranges covering every value seen.
  Time is the median of 500 calls of one photo each, after 50 warm-up calls. The webcam's detector
  weights are InsightFace's, released for non-commercial research only.
