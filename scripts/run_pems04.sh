#!/usr/bin/env bash
set -euo pipefail
python train.py --config configs/pems04.yaml "$@"
