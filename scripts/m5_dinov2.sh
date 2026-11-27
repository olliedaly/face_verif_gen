#!/usr/bin/env bash
# M5's six DINOv2 runs, trained by i_use_arc_btw's code at its original settings: softmax and
# ArcFace with seeds 0, 1 and 2. Its checkpoints from before M5 are gone, so seed 0 is trained
# again too. Each checkpoint stays in i_use_arc_btw's outputs/runs/dinov2-<head>-seed<seed>.
# Once all have trained, each is scored on val and on the five benchmarks, into
# outputs/m5/dinov2-<head>-seed<seed>/eval-val and benchmarks here.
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
    weights="$old/outputs/runs/$name/checkpoint.pt"
    uv run python -m face_verif_gen.evaluate eval.weights="$weights" out_dir="outputs/m5/$name/eval-val"
    uv run python -m face_verif_gen.benchmarks eval.weights="$weights" out_dir="outputs/m5/$name/benchmarks"
done
