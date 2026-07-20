#!/usr/bin/env bash
set -euo pipefail
for ds in pems03 pems04 pems07 pems08; do
  echo "===== ${ds^^} ====="
  python train.py --config "configs/${ds}.yaml" "$@"
done
