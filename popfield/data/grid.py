from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class GridSingleTargetDataset(Dataset):
    """Single-target grid dataset: past target history -> future target."""

    def __init__(
        self,
        raw: np.ndarray,
        target_index: int,
        target_mean: float,
        target_std: float,
        in_len: int,
        out_len: int,
        num_tod: int,
        tod_offset: int = 0,
    ):
        data = raw[:, :, target_index:target_index + 1]
        self.data = (data - target_mean) / (target_std + 1e-8)
        self.in_len = in_len
        self.out_len = out_len
        self.num_tod = num_tod
        self.tod_offset = tod_offset

    def __len__(self):
        return len(self.data) - self.in_len - self.out_len + 1

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.in_len]
        y = self.data[idx + self.in_len: idx + self.in_len + self.out_len]
        tod = (self.tod_offset + idx + self.in_len - 1) % self.num_tod
        return torch.FloatTensor(x), torch.FloatTensor(y), torch.LongTensor([tod])


def _load_grid_npz(path: str | Path) -> np.ndarray:
    obj = np.load(path, allow_pickle=True)
    if "data" not in obj:
        raise KeyError(f"NPZ file must contain key 'data'. Available keys={list(obj.keys())}")
    raw = obj["data"].astype(np.float32)
    if raw.ndim != 3:
        raise ValueError(f"Expected grid data shape (T,N,F), got {raw.shape}")
    if raw.shape[-1] < 2:
        raise ValueError(
            f"Grid NPZ must contain at least 2 features [inflow,outflow], got F={raw.shape[-1]}"
        )
    return raw[:, :, :2]


def _load_grid_csv(path: str | Path) -> np.ndarray:
    """
    Load a LibCity-style .grid/.csv file with columns:
    dyna_id,type,time,row_id,column_id,inflow,outflow.
    Returns (T,N,2) ordered as [inflow, outflow].
    """
    required = ["time", "row_id", "column_id", "inflow", "outflow"]
    df = pd.read_csv(path)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Grid file missing required columns: {sorted(missing)}")
    df = df[required]

    cells = (
        df[["row_id", "column_id"]]
        .drop_duplicates()
        .sort_values(["row_id", "column_id"])
        .reset_index(drop=True)
    )
    cells["cell_id"] = np.arange(len(cells), dtype=np.int64)

    times = np.array(sorted(df["time"].unique()))
    t_count = len(times)
    n_count = len(cells)
    expected = t_count * n_count
    print(f"[Load] Grid rows={len(df):,}  T={t_count:,}  N={n_count:,}  expected={expected:,}")

    df_sorted = df.sort_values(["time", "row_id", "column_id"]).reset_index(drop=True)
    if len(df_sorted) == expected:
        return df_sorted[["inflow", "outflow"]].to_numpy(dtype=np.float32).reshape(t_count, n_count, 2)

    time_to_id = {t: i for i, t in enumerate(times)}
    df2 = df.merge(cells, on=["row_id", "column_id"], how="left", sort=False)
    t_code = df2["time"].map(time_to_id).to_numpy(dtype=np.int64)
    n_code = df2["cell_id"].to_numpy(dtype=np.int64)

    raw = np.zeros((t_count, n_count, 2), dtype=np.float32)
    raw[t_code, n_code, 0] = df2["inflow"].to_numpy(dtype=np.float32)
    raw[t_code, n_code, 1] = df2["outflow"].to_numpy(dtype=np.float32)
    print("[Warn] Missing/irregular grid rows detected; missing cells were filled with 0.")
    return raw


def load_grid_raw(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return _load_grid_npz(path)
    if suffix in {".grid", ".csv", ".txt"}:
        return _load_grid_csv(path)
    raise ValueError(f"Unsupported grid file type: {suffix}. Use .grid, .csv, .txt, or .npz")


def load_grid_data(cfg):
    raw = load_grid_raw(cfg.dataset.data_path)
    t_count, n_count, f_raw = raw.shape

    # CSV parsing can discover the exact number of cells. Keep YAML as a guard for known benchmarks.
    if n_count != cfg.dataset.num_nodes:
        raise ValueError(
            f"NUM_NODES mismatch for {cfg.dataset.name}: config={cfg.dataset.num_nodes}, data={n_count}"
        )
    if f_raw < 2:
        raise ValueError("Grid data must contain [inflow, outflow].")

    t1 = int(t_count * cfg.dataset.train_ratio)
    t2 = int(t_count * (cfg.dataset.train_ratio + cfg.dataset.val_ratio))
    target_idx = cfg.dataset.target_index
    train_target = raw[:t1, :, target_idx]
    target_mean = float(train_target.mean())
    target_std = float(train_target.std())

    print(
        f"[Data] dataset={cfg.dataset.name}  T={t_count:,}  N={n_count}  rawF={f_raw}  "
        f"train/val/test={t1}/{t2-t1}/{t_count-t2}"
    )
    print(
        f"[Data] target={cfg.dataset.target_name}  IN/OUT={cfg.dataset.input_len}/{cfg.dataset.output_len}  "
        f"interval={cfg.dataset.interval_text}  NUM_TOD={cfg.dataset.num_tod}"
    )
    print(
        f"[Norm] train target mean={target_mean:.4f} std={target_std:.4f}  "
        f"metric mask: true >= {cfg.dataset.metric_mask_val:g}"
    )

    def make(split, offset, shuffle):
        ds = GridSingleTargetDataset(
            split[:, :, :2],
            target_index=target_idx,
            target_mean=target_mean,
            target_std=target_std,
            in_len=cfg.dataset.input_len,
            out_len=cfg.dataset.output_len,
            num_tod=cfg.dataset.num_tod,
            tod_offset=offset,
        )
        return DataLoader(
            ds,
            batch_size=cfg.train.batch_size,
            shuffle=shuffle,
            num_workers=cfg.dataset.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=shuffle,
        )

    return (
        make(raw[:t1], 0, True),
        make(raw[t1:t2], t1, False),
        make(raw[t2:], t2, False),
        target_mean,
        target_std,
    )
