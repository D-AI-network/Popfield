# Dataset placement

This repository does **not** redistribute the PeMS datasets.
Place each processed NPZ file as follows:

```text
datasets/
├── PEMS03/PEMS03.npz
├── PEMS04/PEMS04.npz
├── PEMS07/PEMS07.npz
└── PEMS08/PEMS08.npz
```

Each NPZ file must contain a `data` array with shape:

```text
[T, N, F]
```

The released PeMS configs use feature channel `0` as traffic flow, a 60/20/20 chronological split, 12 input steps, 12 output steps, and 288 time-of-day indices.

You may keep the datasets elsewhere and override the path without editing the config:

```bash
python train.py \
  --config configs/pems08.yaml \
  --data_path /absolute/path/to/PEMS08.npz
```
