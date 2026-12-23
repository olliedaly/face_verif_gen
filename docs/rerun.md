# Rerun everything

The project was built in eight milestones, M1 to M8, which name the scripts and output folders.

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

# InsightFace's public model, scored on val as the twelve runs are (downloads it)
uv run python -m face_verif_gen.public_model out_dir=outputs/public_model/eval-val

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

# M8: export, quantise, time and score each IResNet-18 ArcFace run on val with every operation
# int8; measure each operation and the fixes on training photos; score the two fixes on val;
# then all three versions once on test
bash scripts/m8.sh val
uv run python -m face_verif_gen.edge_sensitivity out_dir=outputs/m8/sensitivity
uv run python -m face_verif_gen.edge_sensitivity edge.sensitivity_step=sets out_dir=outputs/m8/sensitivity
bash scripts/m8.sh val edge-bn1 'edge.keep_fp32=[body.0.bn1]'
bash scripts/m8.sh val edge-bn1-int16 'edge.int16_inputs=[body.0.bn1]'
for version in edge edge-bn1 edge-bn1-int16; do bash scripts/m8.sh test $version; done
bash scripts/webcam.sh   # compare two faces from the webcam, offline
uv run python -m face_verif_gen.demo_page out_dir=outputs/demo   # build the web demo

# Error rates by demographic group on BFW (downloads it, 1.4 GB): the twelve runs with one threshold for
# all groups, then with the same FAR in every group, the groups in the training photos, and the web demo's
# 8-bit model. docs/groups.md also compares Black men with Indian men. That takes a second run of
# bfw_same_far with eval.bfw.reference=indian_males, which writes over the first one's same_far.* files.
uv run python -m face_verif_gen.bfw out_dir=outputs/bfw
uv run python -m face_verif_gen.bfw_same_far out_dir=outputs/bfw
uv run python -m face_verif_gen.training_groups out_dir=outputs/bfw
uv run python -m face_verif_gen.bfw "compare.runs=[$run/edge-bn1-int16]" out_dir=outputs/bfw_int8

# The README's plots: the saved results drawn, the NASA photos scored (downloads them), two pairs of
# NASA portraits clear and blurred, and the 8-bit rounding of the stem's channels
uv run python -m face_verif_gen.readme_figures out_dir=outputs/readme
uv run python -m face_verif_gen.nasa_photos out_dir=outputs/readme
uv run python -m face_verif_gen.blurred_pair out_dir=outputs/readme
uv run python -m face_verif_gen.channel_rounding out_dir=outputs/readme
cp outputs/readme/*.png outputs/readme/*.jpg docs/img/

# The README's GIF: webcam.py playing a public-domain NASA clip in place of the camera, recorded from
# the screen. The clip is 13 s of Reid Wiseman from 194.6 s and 11 s of Doug Wheelock from 351 s of
# NASA's "Artemis Media Resource-Interview Soundbites" (images.nasa.gov), each cropped to the
# 720 x 720 square around the face.
bash scripts/webcam.sh pipeline.webcam.camera=data/webcam_video/wiseman_wheelock.mp4
```

M7's generated photos come from [Vec2Face+](https://github.com/HaiyuWu/Vec2Face_plus), cloned
next to this repo, with its own environment and weights as its README describes.

Results are written to `outputs/m6/<split>/`: `compare/compare_<split>.md` for TAR and the
cluster measures, `extras_<split>.md` for the equal error rate, false accept counts, threshold
drift, benchmarks and identification, and `robustness_<split>.md` for the degraded-photo tests and
embedding length, each with its JSON and figures. M7's are in `outputs/m7/`: `slices_val.md` for
the weakness and `arms/arms_<split>.md` for the comparison of arms. M8's are in `outputs/m8/`:
`<version>/edge_<split>.md` compares each version with fp32 (`edge` for every operation int8,
`edge-bn1` for body.0.bn1 in fp32, `edge-bn1-int16` for its 16-bit input), and `sensitivity/`
holds the measurements on training photos. Every number is rebuilt from
each run's saved embeddings, so a metric can be changed and rescored without the models. The
results were made on an NVIDIA RTX 5060 Ti 16 GB with driver 615.78.08, PyTorch 2.14.1 built for
CUDA 13.0, and Python 3.13.15 on Linux; another GPU may give slightly different numbers.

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
