# PopField

Official-style implementation scaffold for **PopField**, a graph-free spatiotemporal forecasting model based on shared population-field interaction.

This repository is refactored from the original experiment script so that the **model implementation is shared across datasets**, while each dataset uses a separate YAML configuration and a loader registry. The released code currently covers the four PeMS benchmarks in the provided experiment code: **PEMS03, PEMS04, PEMS07, and PEMS08**.

## Model at a glance

```text
Input history
   ↓
Flow Projection
   ↓
Temporal Encoder + Time-of-Day Embedding
   ↓
Node Embedding
   ↓
[Independent FFN → Shared Population-Field Mixer] × L
   ↓
Decoder + Last-Value Residual
   ↓
Multi-step Forecast
```

PopField does not use an adjacency matrix, adaptive graph, graph convolution, or pairwise attention in this implementation.

## Repository structure

```text
PopField/
├── configs/                  # Dataset-specific experiment settings
├── datasets/                 # Local data location (not tracked by git)
├── popfield/
│   ├── model.py              # PopField architecture
│   ├── config.py             # YAML configuration loader
│   ├── metrics.py            # MAE/RMSE/MAPE
│   ├── engine.py             # Train/evaluation loops
│   ├── data/pems.py          # PeMS loader and preprocessing
│   └── diagnostics/          # Health and two-layer role diagnostics
├── scripts/                  # One-command dataset scripts
├── tests/                    # Lightweight smoke test
├── train.py
├── evaluate.py
└── run_diagnostics.py
```

## 1. Installation

Python 3.9+ is recommended.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd PopField

pip install -r requirements.txt
```

Optional editable installation:

```bash
pip install -e .
```

For CUDA environments, install the PyTorch build appropriate for your CUDA version before installing the remaining dependencies when necessary.

## 2. Prepare data

Place processed PeMS NPZ files under:

```text
datasets/
├── PEMS03/PEMS03.npz
├── PEMS04/PEMS04.npz
├── PEMS07/PEMS07.npz
└── PEMS08/PEMS08.npz
```

Each NPZ file must contain:

```python
np.load(path)["data"]  # shape: [T, N, F]
```

See [`datasets/README.md`](datasets/README.md) for details.

## 3. Train

### PEMS03

```bash
python train.py --config configs/pems03.yaml
```

### PEMS04

```bash
python train.py --config configs/pems04.yaml
```

### PEMS07

```bash
python train.py --config configs/pems07.yaml
```

### PEMS08

```bash
python train.py --config configs/pems08.yaml
```

Equivalent helper scripts are available:

```bash
bash scripts/run_pems08.sh
```

Run all four sequentially:

```bash
bash scripts/run_all.sh
```

## 4. Override paths or runtime settings

You do not need to edit source files.

```bash
python train.py \
  --config configs/pems08.yaml \
  --data_path /path/to/PEMS08.npz \
  --save_dir ./outputs/custom_pems08 \
  --epochs 100 \
  --batch_size 32 \
  --device cuda
```

Disable final post-hoc layer-role diagnostics:

```bash
python train.py --config configs/pems08.yaml --no_role_diag
```

## 5. Outputs

For the default PEMS08 config:

```text
outputs/PEMS08/
├── best_model.pt
├── metrics.json
├── config_resolved.json
└── layer_role.json
```

The checkpoint stores the model state, train-set normalization statistics, resolved configuration, final metrics, and optional layer-role diagnostics.

## 6. Evaluate a saved checkpoint

```bash
python evaluate.py \
  --config configs/pems08.yaml \
  --checkpoint outputs/PEMS08/best_model.pt
```

## 7. Run layer-role diagnostics separately

```bash
python run_diagnostics.py \
  --config configs/pems08.yaml \
  --checkpoint outputs/PEMS08/best_model.pt
```

These diagnostics are post-hoc interventions only; they do not retrain or modify model parameters.

## 8. Use PopField as a Python module

```python
import torch
from popfield import PopField

model = PopField(
    num_nodes=170,
    input_len=12,
    output_len=12,
    in_feat=1,
    d_model=64,
    num_layers=2,
    num_tod=288,
)

x = torch.randn(4, 12, 170, 1)
tod = torch.randint(0, 288, (4, 1))
y_hat = model(x, tod)
print(y_hat.shape)  # [4, 12, 170, 1]
```

## 9. Reproducibility notes

The default configs preserve the behavior of the provided PeMS experiment script:

- chronological train/validation/test split: 60% / 20% / 20%
- normalization statistics computed from the training portion only
- traffic flow feature index: 0
- input/output length: 12 / 12
- hidden dimension: 64
- number of interaction blocks: 2
- batch size: 32
- AdamW, learning rate `1e-3`, weight decay `1e-4`
- early stopping patience: 15
- gradient clipping: 5.0
- best validation-MAE checkpoint used for test evaluation
- last-value residual prediction enabled
- independent FFN modules per layer
- one population-field mixer shared across layer positions

## 10. Important release note

The current public scaffold covers the **four PeMS datasets present in the supplied source code**. NYCTaxi, CHIBike, and T-Drive should be added only with their exact preprocessing/evaluation protocols rather than forcing them through the PeMS loader. This avoids silently changing the experimental protocol.

## Refactor verification

See [`docs/REFACTOR_NOTES.md`](docs/REFACTOR_NOTES.md) for the architecture-equivalence checks performed while converting the original single-file experiment into this repository.

## License

This repository includes the permissive MIT License. Replace the copyright holder text before public release if needed.
