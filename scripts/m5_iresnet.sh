#!/usr/bin/env bash
# M5's five new IResNet-18 runs, one after another: softmax with seeds 0, 1 and 2, and ArcFace
# with seeds 1 and 2 (M4's run is ArcFace with seed 0). Each run's folder is
# outputs/m5/iresnet18-<head>-seed<seed>. Once all have trained, each is scored on val and on the
# five benchmarks, into eval-val and benchmarks inside its folder.
#
#   bash scripts/m5_iresnet.sh
set -euo pipefail

uv run python -m face_verif_gen.train -m experiment=m5 head=softmax seed=0,1,2
uv run python -m face_verif_gen.train -m experiment=m5 head=arcface seed=1,2

for run in outputs/m5/iresnet18-softmax-seed{0,1,2} outputs/m5/iresnet18-arcface-seed{1,2}; do
    uv run python -m face_verif_gen.evaluate eval.weights="$run/model.pt" out_dir="$run/eval-val"
    uv run python -m face_verif_gen.benchmarks eval.weights="$run/model.pt" out_dir="$run/benchmarks"
done
