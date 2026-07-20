from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..config import ExperimentConfig


class PEMSDataset(Dataset):
    def __init__(
        self,
        data: np.ndarray,
        mean: float,
        std: float,
        in_len: int,
        out_len: int,
        flow_index: int = 0,
        num_tod: int = 288,
        tod_offset: int = 0,
    ):
        data = data[:, :, flow_index : flow_index + 1]
        self.x = (data - mean) / (std + 1e-8)
        self.in_len = in_len
        self.out_len = out_len
        self.num_tod = num_tod
        self.tod_off = tod_offset

    def __len__(self):
        return len(self.x) - self.in_len - self.out_len + 1

    def __getitem__(self, idx):
        x = self.x[idx : idx + self.in_len]
        y = self.x[idx + self.in_len : idx + self.in_len + self.out_len, :, 0:1]
        tod = (self.tod_off + idx + self.in_len - 1) % self.num_tod
        return torch.FloatTensor(x), torch.FloatTensor(y), torch.LongTensor([tod])


def _load_npz_data(path: str) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {p}\n"
            "Place the dataset under datasets/<DATASET>/ or edit dataset.data_path in the YAML config."
        )
    with np.load(p) as npz:
        if "data" not in npz:
            raise KeyError(f"Expected NPZ key 'data' in {p}; found keys={list(npz.keys())}")
        raw = npz["data"].astype(np.float32)
    if raw.ndim != 3:
        raise ValueError(f"Expected data shape [T, N, F], got {raw.shape}")
    return raw


def load_pems_data(cfg: ExperimentConfig) -> Tuple[DataLoader, DataLoader, DataLoader, float, float]:
    dcfg = cfg.dataset
    raw = _load_npz_data(dcfg.data_path)
    t, n, f_raw = raw.shape

    if n != dcfg.num_nodes:
        raise ValueError(f"NUM_NODES mismatch: config={dcfg.num_nodes}, data={n}")
    if dcfg.flow_index < 0 or dcfg.flow_index >= f_raw:
        raise ValueError(f"flow_index={dcfg.flow_index} is invalid for raw feature size F={f_raw}")

    t1 = int(t * dcfg.train_ratio)
    t2 = int(t * (dcfg.train_ratio + dcfg.val_ratio))

    flow = raw[:, :, dcfg.flow_index]
    mean = float(flow[:t1].mean())
    std = float(flow[:t1].std())

    print(
        f"[Data] dataset={dcfg.name}  T={t}  N={n}  rawF={f_raw}  "
        f"train/val/test={t1}/{t2 - t1}/{t - t2}"
    )
    print(
        f"[Data] input=flow-only  IN_FEAT={dcfg.in_feat}  "
        f"flow mean={mean:.4f}  flow std={std:.4f}"
    )

    def make(split, offset: int, shuffle: bool):
        ds = PEMSDataset(
            split,
            mean,
            std,
            dcfg.input_len,
            dcfg.output_len,
            flow_index=dcfg.flow_index,
            num_tod=dcfg.num_tod,
            tod_offset=offset,
        )
        if len(ds) <= 0:
            raise ValueError(
                f"Split is too short for input_len={dcfg.input_len}, output_len={dcfg.output_len}."
            )
        return DataLoader(
            ds,
            batch_size=cfg.train.batch_size,
            shuffle=shuffle,
            num_workers=dcfg.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=shuffle,
        )

    return (
        make(raw[:t1], 0, True),
        make(raw[t1:t2], t1, False),
        make(raw[t2:], t2, False),
        mean,
        std,
    )
