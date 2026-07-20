from __future__ import annotations

import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from .metrics import masked_mae, masked_mape, masked_rmse


def train_epoch(model, loader, optimizer, mean, std, device, clip_grad: float = 5.0):
    model.train()
    total_mae = 0.0
    count = 0
    mt = torch.tensor(mean, device=device, dtype=torch.float32)
    st = torch.tensor(std, device=device, dtype=torch.float32)

    for x, y, tod in loader:
        x, y, tod = x.to(device), y.to(device), tod.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(x, tod)
        pred_r = out * st + mt
        y_r = y * st + mt
        loss = masked_mae(pred_r, y_r)
        if torch.isnan(loss) or torch.isinf(loss):
            optimizer.zero_grad(set_to_none=True)
            continue
        loss.backward()
        has_nan = any(
            p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
            for p in model.parameters()
        )
        if has_nan:
            optimizer.zero_grad(set_to_none=True)
            continue
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        total_mae += loss.item()
        count += 1
    return total_mae / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, mean, std, device) -> Dict[str, float]:
    model.eval()
    mt = torch.tensor(mean, device=device, dtype=torch.float32)
    st = torch.tensor(std, device=device, dtype=torch.float32)
    maes, rmses, mapes = [], [], []
    for x, y, tod in loader:
        x, y, tod = x.to(device), y.to(device), tod.to(device)
        out = model(x, tod)
        pred_r = out * st + mt
        y_r = y * st + mt
        maes.append(masked_mae(pred_r, y_r).item())
        rmses.append(masked_rmse(pred_r, y_r).item())
        mapes.append(masked_mape(pred_r, y_r).item())
    return {
        "mae": float(np.mean(maes)),
        "rmse": float(np.mean(rmses)),
        "mape": float(np.mean(mapes)),
    }


@torch.no_grad()
def measure_inference_time(model, loader, device, warmup: int = 5, repeat: int = 20) -> float:
    model.eval()
    times = []
    used = 0
    for idx, (x, _, tod) in enumerate(loader):
        x, tod = x.to(device), tod.to(device)
        if idx < warmup:
            _ = model(x, tod)
            continue
        if used >= repeat:
            break
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(x, tod)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
        used += 1
    return float(np.mean(times)) if times else float("nan")
