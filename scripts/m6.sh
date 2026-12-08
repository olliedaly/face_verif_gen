#!/usr/bin/env bash
# M6: the comparison and the evaluation extras X1 to X7 for the twelve runs in
# configs/compare/m5.yaml, on val while developing, then once on test. Results go to
# outputs/m6/<split>: compare/ (TAR at FAR and the cluster metrics), extras_<split>.md (X1 to X5)
# and robustness_<split>.md (X6 and X7), each with its JSON and figures.
#
#   bash scripts/m6.sh val    # from M5's val evaluations
#   bash scripts/m6.sh test   # once: embeds every run on test first
set -euo pipefail

split=${1:?give the split: val or test}
out="outputs/m6/$split"
config="from omegaconf import OmegaConf; c = OmegaConf.load('configs/compare/m5.yaml')"
runs=$(uv run python -c "$config; print(*c.runs)")
reference=$(uv run python -c "$config; print(c.culprit_reference)")

if [ "$split" = test ]; then
    # Scored once each here, culprit overlap included; compare.py then reads these results
    # rather than scoring all twelve again.
    for run in $runs; do
        weights="$run/model.pt"
        [ -e "$weights" ] || weights="$run/checkpoint.pt"
        uv run python -m face_verif_gen.evaluate eval.split=test eval.weights="$weights" \
            eval.culprit_reference="$reference" out_dir="$run/eval-test"
    done
    rescore=false
else
    rescore=true  # M5's val results were scored before culprit overlap had a reference
fi
uv run python -m face_verif_gen.compare eval.split="$split" compare.rescore="$rescore" out_dir="$out/compare"
uv run python -m face_verif_gen.extras eval.split="$split" out_dir="$out" hydra.run.dir="$out/.hydra-extras"
uv run python -W ignore::DeprecationWarning -m face_verif_gen.robustness eval.split="$split" out_dir="$out" hydra.run.dir="$out/.hydra-robustness"
