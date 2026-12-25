# PopField

The supplementary materials, including additional experimental results and implementation details, will be made available in a future version of the paper on arXiv.

Graph-free spatiotemporal forecasting via shared **population-field interaction**.

This repository supports **seven datasets with one training entry point**:

- Traffic sensors: PEMS03, PEMS04, PEMS07, PEMS08
- Grid mobility: NYCTaxi, CHIBike, T-Drive

The model code is shared. Dataset-specific differences are isolated in YAML configs and data loaders.

## Repository structure

```text
PopField/
├── configs/
│   ├── pems03.yaml
│   ├── pems04.yaml
│   ├── pems07.yaml
│   ├── pems08.yaml
│   ├── nyctaxi.yaml
│   ├── chibike.yaml
│   └── tdrive.yaml
├── datasets/
├── popfield/
│   ├── model.py
│   ├── config.py
│   ├── metrics.py
│   ├── engine.py
│   ├── data/
│   │   ├── pems.py
│   │   └── grid.py
│   └── diagnostics/
├── scripts/
├── train.py
├── evaluate.py
└── run_diagnostics.py
```

## Installation

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd PopField
pip install -r requirements.txt
```

## Data preparation

### PeMS

```text
datasets/
├── PEMS03/PEMS03.npz
├── PEMS04/PEMS04.npz
├── PEMS07/PEMS07.npz
└── PEMS08/PEMS08.npz
```

Each NPZ must contain `data` with shape `[T, N, F]`.

### Grid mobility

Default paths:

```text
datasets/
├── NYCTaxi/NYCTaxi.grid
├── CHIBike/CHIBike.grid
└── TDrive/T-Drive.grid
```

Supported formats: `.grid`, `.csv`, `.txt`, or `.npz`.

LibCity-style text files must contain:

```text
time,row_id,column_id,inflow,outflow
```

Extra columns such as `dyna_id` and `type` are allowed. NPZ files must contain a `data` array with shape `[T, N, F>=2]`, where the first two channels are `[inflow, outflow]`.

`.geo` files are not required because PopField does not use adjacency or geographic edges.

## Train

### PeMS

```bash
python train.py --config configs/pems03.yaml
python train.py --config configs/pems04.yaml
python train.py --config configs/pems07.yaml
python train.py --config configs/pems08.yaml
```

### Grid

```bash
python train.py --config configs/nyctaxi.yaml
python train.py --config configs/chibike.yaml
python train.py --config configs/tdrive.yaml
```

Helper scripts:

```bash
bash scripts/run_nyctaxi.sh
bash scripts/run_chibike.sh
bash scripts/run_tdrive.sh
bash scripts/run_all_grid.sh
```

Run all seven sequentially:

```bash
bash scripts/run_all.sh
```

## Grid benchmark protocol

| Dataset | Nodes | Target in default config | Interval | Input → Output | Split | Metric mask |
|---|---:|---|---|---|---|---:|
| NYCTaxi | 75 | inflow/outflow | 30 min | 6 → 1 | 7:1:2 | true ≥ 10 |
| CHIBike | 270 | inflow/outflow | 30 min | 6 → 1 | 7:1:2 | true ≥ 5 |
| T-Drive | 1024 | inflow/outflow | 60 min | 6 → 1 | 7:1:2 | true ≥ 10 |

Only the selected target channel is used as input and output for the grid benchmark.

Override the target without editing source code:

```bash
python train.py --config configs/nyctaxi.yaml --target outflow
```

Override a path:

```bash
python train.py \
  --config configs/tdrive.yaml \
  --data_path /path/to/T-Drive.grid
```

## Evaluate

```bash
python evaluate.py \
  --config configs/chibike.yaml \
  --checkpoint outputs/CHIBike/best_model.pt
```

## Diagnostics

```bash
python run_diagnostics.py \
  --config configs/nyctaxi.yaml \
  --checkpoint outputs/NYCTaxi/best_model.pt
```

Diagnostics are post-hoc and do not retrain the model.

## Model behavior across dataset families

The population-field blocks, node embeddings, FFNs, shared population-field mixer, decoder, and last-value residual are common across all datasets.

The provided original experiment codes differ only at the input adapter:

- **PeMS:** a learnable scalar `FlowProjection` is applied before the temporal encoder.
- **Grid:** the selected single target is already scalar and is passed directly to the temporal encoder.

The implementation preserves this distinction instead of adding an extra parameter to the grid model.

## Outputs

Each run stores:

```text
outputs/<DATASET>/
├── best_model.pt
├── metrics.json
├── config_resolved.json
└── layer_role.json
```

## License

MIT. Replace the copyright-holder text before public release if needed.
