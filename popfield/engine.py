from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .metrics import (
    finalize_metric_accumulator,
    mae_loss,
    new_metric_accumulator,
    update_metric_accumulator,
)


def train_epoch(
    model,
    loader,
    optimizer,
    mean,
    std,
    device,
    clip_grad: float = 5.0,
    metric_mask_val: Optional[float] = None,
):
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
        loss = mae_loss(pred_r, y_r, metric_mask_val)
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
def evaluate(model, loader, mean, std, device, metric_mask_val: Optional[float] = None) -> Dict[str, float]:
    model.eval()
    mt = torch.tensor(mean, device=device, dtype=torch.float32)
    st = torch.tensor(std, device=device, dtype=torch.float32)
    store = new_metric_accumulator(metric_mask_val)
    for x, y, tod in loader:
        x, y, tod = x.to(device), y.to(device), tod.to(device)
        out = model(x, tod)
        pred_r = out * st + mt
        y_r = y * st + mt
        update_metric_accumulator(store, pred_r, y_r, metric_mask_val)
    return finalize_metric_accumulator(store)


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
