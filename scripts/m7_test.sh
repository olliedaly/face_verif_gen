#!/usr/bin/env bash
# M7 on test, once: tag the test photos, embed them with each of the 9 M7 runs, then compare the
# arms with the baseline runs on the weakness. The baseline runs' test embeddings come from M6.
#
#   bash scripts/m7_test.sh
set -euo pipefail

uv run python -m face_verif_gen.tags gap.split=test out_dir=outputs/m7

for arm in turned-generated ordinary-generated turned-real; do
    for seed in 0 1 2; do
        run="outputs/m7/runs/$arm-seed$seed"
        uv run python -m face_verif_gen.evaluate eval.split=test eval.weights="$run/model.pt" \
            out_dir="$run/eval-test"
    done
done

uv run python -m face_verif_gen.arms eval.split=test gap.split=test out_dir=outputs/m7/arms
