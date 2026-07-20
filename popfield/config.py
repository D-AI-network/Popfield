from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml


@dataclass
class DatasetConfig:
    name: str
    data_path: str
    num_nodes: int
    loader: str = "pems"
    in_feat: int = 1
    flow_index: int = 0
    target_name: str = "flow"
    target_index: int = 0
    input_len: int = 12
    output_len: int = 12
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    num_tod: int = 288
    num_workers: int = 2
    metric_mask_val: Optional[float] = None
    interval_text: str = "5min"


@dataclass
class ModelConfig:
    d_model: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    use_last_residual: bool = True
    stable_init: bool = True


@dataclass
class TrainConfig:
    batch_size: int = 32
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15
    clip_grad: float = 5.0
    seed: int = 42
    device: str = "auto"
    lr_factor: float = 0.5
    lr_patience: int = 5


@dataclass
class DiagnosticConfig:
    interval: int = 5
    gate_sat_eps: float = 0.05
    min_std: float = 1e-6
    min_grad_norm: float = 1e-12
    run_layer_role_diag: bool = True
    role_diag_batches: int = 20
    role_diag_cka_rows: int = 4096
    role_diag_split: str = "test"


@dataclass
class OutputConfig:
    save_dir: str = "outputs/default"


@dataclass
class ExperimentConfig:
    dataset: DatasetConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    diagnostics: DiagnosticConfig = field(default_factory=DiagnosticConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    config_path: Optional[str] = field(default=None, repr=False)

    @property
    def device(self) -> str:
        if self.train.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.train.device

    @property
    def is_grid(self) -> bool:
        return self.dataset.loader.lower() == "grid"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("config_path", None)
        return data


def _resolve_repo_relative(value: str, config_path: Path) -> str:
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    repo_root = config_path.resolve().parent.parent
    return str((repo_root / path).resolve())


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "dataset" not in raw:
        raise ValueError("Config must contain a 'dataset' section.")

    dataset = DatasetConfig(**raw["dataset"])
    model = ModelConfig(**raw.get("model", {}))
    train = TrainConfig(**raw.get("train", {}))
    diagnostics = DiagnosticConfig(**raw.get("diagnostics", {}))
    output = OutputConfig(**raw.get("output", {}))

    dataset.data_path = _resolve_repo_relative(dataset.data_path, config_path)
    output.save_dir = _resolve_repo_relative(output.save_dir, config_path)

    cfg = ExperimentConfig(
        dataset=dataset,
        model=model,
        train=train,
        diagnostics=diagnostics,
        output=output,
        config_path=str(config_path),
    )

    if not 0 < cfg.dataset.train_ratio < 1:
        raise ValueError("dataset.train_ratio must be in (0, 1).")
    if not 0 < cfg.dataset.val_ratio < 1:
        raise ValueError("dataset.val_ratio must be in (0, 1).")
    if cfg.dataset.train_ratio + cfg.dataset.val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be < 1.")
    if cfg.model.num_layers < 1:
        raise ValueError("model.num_layers must be >= 1.")
    if cfg.diagnostics.role_diag_split not in {"val", "test"}:
        raise ValueError("diagnostics.role_diag_split must be 'val' or 'test'.")
    if cfg.dataset.loader.lower() not in {"pems", "grid"}:
        raise ValueError("dataset.loader must be 'pems' or 'grid'.")
    if cfg.is_grid:
        if cfg.dataset.target_name.lower() not in {"inflow", "outflow"}:
            raise ValueError("Grid target_name must be 'inflow' or 'outflow'.")
        expected_idx = 0 if cfg.dataset.target_name.lower() == "inflow" else 1
        if cfg.dataset.target_index != expected_idx:
            raise ValueError(
                f"target_name={cfg.dataset.target_name!r} requires target_index={expected_idx}."
            )
        if cfg.dataset.metric_mask_val is None:
            raise ValueError("Grid configs must set dataset.metric_mask_val.")

    return cfg
