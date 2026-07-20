from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch


def masked_mae(pred, true, null_val=0.0):
    mask = (true.abs() > null_val).float()
    return (torch.abs(pred - true) * mask).sum() / (mask.sum() + 1e-8)


def masked_rmse(pred, true, null_val=0.0):
    mask = (true.abs() > null_val).float()
    return torch.sqrt(((pred - true) ** 2 * mask).sum() / (mask.sum() + 1e-8))


def masked_mape(pred, true, null_val=1.0):
    mask = (true.abs() > null_val).float()
    return (
        ((pred - true).abs() / (true.abs() + 1e-8) * mask).sum()
        / (mask.sum() + 1e-8)
    ) * 100.0


def threshold_mask(true: torch.Tensor, threshold: float) -> torch.Tensor:
    """PDFormer/LibCity-style grid mask used by the supplied benchmark code."""
    true2 = true.clone()
    true2[torch.abs(true2) < 1e-4] = 0.0
    return ((true2 != 0.0) & (true2 >= float(threshold))).float()


def mae_loss(pred: torch.Tensor, true: torch.Tensor, metric_mask_val: Optional[float] = None):
    if metric_mask_val is None:
        return masked_mae(pred, true)
    mask = threshold_mask(true, metric_mask_val)
    return (torch.abs(pred - true) * mask).sum() / (mask.sum() + 1e-8)


def batch_metrics(pred: torch.Tensor, true: torch.Tensor, metric_mask_val: Optional[float] = None) -> Dict[str, float]:
    if metric_mask_val is None:
        return {
            "mae": float(masked_mae(pred, true).item()),
            "rmse": float(masked_rmse(pred, true).item()),
            "mape": float(masked_mape(pred, true).item()),
        }

    err = pred - true
    mask = threshold_mask(true, metric_mask_val)
    cnt = float(mask.sum().item())
    denom = max(cnt, 1.0)
    return {
        "mae": float((err.abs() * mask).sum().item() / denom),
        "rmse": float(np.sqrt(((err ** 2) * mask).sum().item() / denom)),
        "mape": float(100.0 * ((err.abs() / (true.abs() + 1e-8)) * mask).sum().item() / denom),
        "mask_count": cnt,
    }


def new_metric_accumulator(metric_mask_val: Optional[float] = None):
    if metric_mask_val is None:
        return {"mode": "batch_mean", "mae": [], "rmse": [], "mape": []}
    return {
        "mode": "threshold_sum",
        "abs_sum": 0.0,
        "sq_sum": 0.0,
        "ape_sum": 0.0,
        "cnt": 0.0,
    }


def update_metric_accumulator(store, pred: torch.Tensor, true: torch.Tensor, metric_mask_val: Optional[float] = None):
    if metric_mask_val is None:
        m = batch_metrics(pred, true, None)
        store["mae"].append(m["mae"])
        store["rmse"].append(m["rmse"])
        store["mape"].append(m["mape"])
        return store

    err = pred - true
    mask = threshold_mask(true, metric_mask_val)
    store["abs_sum"] += float((err.abs() * mask).sum().item())
    store["sq_sum"] += float(((err ** 2) * mask).sum().item())
    store["ape_sum"] += float(((err.abs() / (true.abs() + 1e-8)) * mask).sum().item())
    store["cnt"] += float(mask.sum().item())
    return store


def finalize_metric_accumulator(store):
    if store["mode"] == "batch_mean":
        return {
            "mae": float(np.mean(store["mae"])) if store["mae"] else float("nan"),
            "rmse": float(np.mean(store["rmse"])) if store["rmse"] else float("nan"),
            "mape": float(np.mean(store["mape"])) if store["mape"] else float("nan"),
        }

    cnt = max(store["cnt"], 1.0)
    return {
        "mae": float(store["abs_sum"] / cnt),
        "rmse": float(np.sqrt(store["sq_sum"] / cnt)),
        "mape": float(100.0 * store["ape_sum"] / cnt),
        "mask_count": float(store["cnt"]),
    }
