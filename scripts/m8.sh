#!/usr/bin/env bash
# M8: each IResNet-18 ArcFace run in configs/edge/default.yaml exported to ONNX, quantised to int8
# and timed (edge.py); its int8 file evaluated on the split and, on val, on the benchmarks; then
# int8 compared with fp32 (edge_compare.py). Results go to <run>/<folder>/ and
# outputs/m8/<folder>/. Latency is measured while this runs, so nothing else should be using the
# CPU. Settings after the folder are passed to edge.py, such as which operations stay fp32.
#
#   bash scripts/m8.sh val                                             # all int8, in edge/
#   bash scripts/m8.sh val edge-mixed 'edge.keep_fp32=[stem.0,output.3]'
#   bash scripts/m8.sh test [folder]   # once, after val: embeds each int8 file on test
set -euo pipefail

split=${1:?give the split: val or test}
folder=${2:-edge}
settings=("${@:3}")
runs=$(uv run python -c "from omegaconf import OmegaConf; print(*OmegaConf.load('configs/edge/default.yaml').runs)")

for run in $runs; do
    if [ "$split" = val ]; then
        weights="$run/model.pt"
        [ -e "$weights" ] || weights="$run/checkpoint.pt"
        uv run python -m face_verif_gen.edge eval.weights="$weights" out_dir="$run/$folder" \
            "${settings[@]}"
        uv run python -m face_verif_gen.benchmarks eval.weights="$run/$folder/int8.onnx" \
            out_dir="$run/$folder/benchmarks"
    fi
    uv run python -m face_verif_gen.evaluate eval.split="$split" \
        eval.weights="$run/$folder/int8.onnx" out_dir="$run/$folder/eval-$split"
done
uv run python -m face_verif_gen.edge_compare eval.split="$split" edge.folder="$folder" \
    out_dir="outputs/m8/$folder"
