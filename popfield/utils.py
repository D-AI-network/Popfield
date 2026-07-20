from __future__ import annotations

import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def hr(char: str = "─", width: int = 96) -> None:
    print(char * width)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_params(model: Optional[nn.Module]) -> int:
    if model is None:
        return 0
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_mem_stat(tag: str = "") -> None:
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1024 ** 2
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    reserved = torch.cuda.memory_reserved() / 1024 ** 2
    print(f"  [MEM {tag}] alloc={alloc:.1f}MB  peak={peak:.1f}MB  reserved={reserved:.1f}MB")


def tensor_stat(name: str, t: Optional[torch.Tensor], indent: int = 4) -> None:
    sp = " " * indent
    if t is None:
        print(f"{sp}{name:32s} None")
        return
    td = t.detach().float()
    finite = torch.isfinite(td)
    if not finite.all():
        bad = (~finite).sum().item()
        print(f"{sp}{name:32s} *** NaN/Inf count={bad} ***")
        return
    print(
        f"{sp}{name:32s} shape={tuple(td.shape)}  "
        f"mean={td.mean().item():.4f}  std={td.std(unbiased=False).item():.4f}  "
        f"min={td.min().item():.4f}  max={td.max().item():.4f}  "
        f"abs={td.abs().mean().item():.4f}"
    )


def safe_scalar(x) -> float:
    if torch.is_tensor(x):
        return float(x.detach().float().cpu().item())
    return float(x)


def cosine_mean(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a2 = a.detach().float().reshape(-1, a.shape[-1])
    b2 = b.detach().float().reshape(-1, b.shape[-1])
    return F.cosine_similarity(a2, b2, dim=-1, eps=eps).mean()


def ratio_norm(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    an = a.detach().float().norm(dim=-1)
    bn = b.detach().float().norm(dim=-1)
    return (an / (bn + eps)).mean()


def health_flag(value, low: Optional[float] = None, high: Optional[float] = None) -> str:
    value = safe_scalar(value)
    if not np.isfinite(value):
        return "FAIL"
    if low is not None and value < low:
        return "WARN"
    if high is not None and value > high:
        return "WARN"
    return "OK"


def pearson_corr_torch(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    if denom.item() < eps:
        return torch.zeros((), device=a.device)
    return (a * b).sum() / (denom + eps)


def linear_cka(x: torch.Tensor, y: torch.Tensor, max_rows: int = 4096, eps: float = 1e-12) -> torch.Tensor:
    """Centered linear CKA. x/y: (..., D)."""
    x = x.detach().float().reshape(-1, x.shape[-1])
    y = y.detach().float().reshape(-1, y.shape[-1])
    rows = min(x.shape[0], y.shape[0], max_rows)
    if rows <= 1:
        return torch.zeros((), device=x.device)
    if x.shape[0] > rows:
        idx = torch.linspace(0, x.shape[0] - 1, rows, device=x.device).long()
        x = x.index_select(0, idx)
        y = y.index_select(0, idx)
    else:
        x = x[:rows]
        y = y[:rows]
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xy = x.transpose(0, 1) @ y
    xx = x.transpose(0, 1) @ x
    yy = y.transpose(0, 1) @ y
    hsic = xy.pow(2).sum()
    denom = torch.sqrt(xx.pow(2).sum() * yy.pow(2).sum())
    return hsic / (denom + eps)


def flatten_module_params(module: nn.Module) -> torch.Tensor:
    parts = [p.detach().float().reshape(-1).cpu() for p in module.parameters() if p.requires_grad]
    if not parts:
        return torch.zeros(1)
    return torch.cat(parts)
