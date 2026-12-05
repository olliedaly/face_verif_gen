#!/usr/bin/env bash
# M5's six DINOv2 runs, trained by i_use_arc_btw's code at its original settings: softmax and
# ArcFace with seeds 0, 1 and 2. Its checkpoints from before M5 are gone, so seed 0 is trained
# again too. Each checkpoint stays in i_use_arc_btw's outputs/runs/dinov2-<head>-seed<seed>, and
# is linked from outputs/m5/dinov2-<head>-seed<seed>/checkpoint.pt here, so every M5 run folder
# holds its weights. Once all have trained, each is scored on val and on the five benchmarks, into
# that folder's eval-val and benchmarks.
#
#   bash scripts/m5_dinov2.sh [i_use_arc_btw's folder, by default ../i_use_arc_btw]
set -euo pipefail

old=$(realpath "${1:-../i_use_arc_btw}")
names=()
for head in softmax arcface; do
    for seed in 0 1 2; do
        names+=("dinov2-$head-seed$seed")
        (cd "$old" && uv run scripts/train.py --head "$head" --seed "$seed" --name "${names[-1]}")
    done
done

for name in "${names[@]}"; do
    mkdir -p "outputs/m5/$name"
    ln -sfn "$old/outputs/runs/$name/checkpoint.pt" "outputs/m5/$name/checkpoint.pt"
    weights="outputs/m5/$name/checkpoint.pt"
    uv run python -m face_verif_gen.evaluate eval.weights="$weights" out_dir="outputs/m5/$name/eval-val"
    uv run python -m face_verif_gen.benchmarks eval.weights="$weights" out_dir="outputs/m5/$name/benchmarks"
done
