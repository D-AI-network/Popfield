#!/usr/bin/env bash
set -e
python train.py --config configs/pems03.yaml "$@"
python train.py --config configs/pems04.yaml "$@"
python train.py --config configs/pems07.yaml "$@"
python train.py --config configs/pems08.yaml "$@"
python train.py --config configs/nyctaxi.yaml "$@"
python train.py --config configs/chibike.yaml "$@"
python train.py --config configs/tdrive.yaml "$@"
