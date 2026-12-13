#!/usr/bin/env bash
# Runs webcam.py cut off from every network. unshare starts it in a new network namespace whose
# only device is a switched-off loopback, so nothing it runs can reach the internet or the local
# network; the camera and the window still work, as neither goes through a network. webcam.py
# itself refuses to start if it finds a network device.
#   bash scripts/webcam.sh [settings, e.g. pipeline.webcam.threads=6]
set -euo pipefail
cd "$(dirname "$0")/.."
exec unshare --user --map-current-user --net -- uv run --offline --frozen python -m face_verif_gen.webcam "$@"
