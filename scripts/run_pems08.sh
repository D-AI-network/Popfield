#!/usr/bin/env bash
set -euo pipefail
python train.py --config configs/pems08.yaml "$@"
