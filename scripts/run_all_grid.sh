#!/usr/bin/env bash
set -e
python train.py --config configs/nyctaxi.yaml "$@"
python train.py --config configs/chibike.yaml "$@"
python train.py --config configs/tdrive.yaml "$@"
