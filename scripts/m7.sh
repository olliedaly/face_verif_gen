#!/usr/bin/env bash
# M7's retraining: IResNet-18 ArcFace with each arm's photos added, seeds 0, 1 and 2, one run
# after another. Each run's folder is outputs/m7/runs/<arm>-seed<seed>. Once all have trained,
# each is scored on val and on the five benchmarks, into eval-val and benchmarks in its folder.
# The arms' photos must exist first (m7_data.py and scripts/m7_vec2face.py).
#
#   bash scripts/m7.sh
set -euo pipefail

arms=(turned-generated ordinary-generated turned-real)
for arm in "${arms[@]}"; do
    uv run python -m face_verif_gen.train -m experiment=m7 m7_arm="$arm" seed=0,1,2
done

for arm in "${arms[@]}"; do
    for seed in 0 1 2; do
        run="outputs/m7/runs/$arm-seed$seed"
        uv run python -m face_verif_gen.evaluate eval.weights="$run/model.pt" out_dir="$run/eval-val"
        uv run python -m face_verif_gen.benchmarks eval.weights="$run/model.pt" out_dir="$run/benchmarks"
    done
done
