from __future__ import annotations

import torch

from ..metrics import batch_metrics, mae_loss
from ..utils import gpu_mem_stat, health_flag, hr, reset_peak, safe_scalar, tensor_stat


@torch.no_grad()
def print_forward_health(diag, cfg, title="Forward module health"):
    print(f"\n  [{title}]")
    checks = [
        ("Input signal varies", diag.get("x_flow_std", 0.0), cfg.diagnostics.min_std, None),
        ("Temporal projection varies", diag.get("temporal_raw_std", 0.0), cfg.diagnostics.min_std, None),
        ("TOD embedding has magnitude", diag.get("tod_embedding_norm", 0.0), cfg.diagnostics.min_std, None),
        ("Node embeddings differ", diag.get("node_embedding_across_node_std", 0.0), cfg.diagnostics.min_std, None),
        ("Node embedding contributes", diag.get("node_embedding_to_temporal_ratio", 0.0), 1e-5, None),
        ("Decoder produces correction", diag.get("decoder_delta_abs_mean", 0.0), 1e-10, None),
    ]
    for idx in range(cfg.model.num_layers):
        checks.extend(
            [
                (f"Layer {idx} FFN changes hidden", diag.get(f"layer{idx}_ffn_change_ratio", 0.0), 1e-5, None),
                (f"Layer {idx} total block changes hidden", diag.get(f"layer{idx}_total_change_ratio", 0.0), 1e-5, None),
                (f"Layer {idx} population field exists", diag.get(f"layer{idx}_z_global_norm", 0.0), 1e-5, None),
                (f"Layer {idx} context active", diag.get(f"layer{idx}_context_norm", 0.0), 1e-8, None),
                (f"Layer {idx} population update active", diag.get(f"layer{idx}_h_sp_norm", 0.0), 1e-8, None),
            ]
        )
    for name, value, low, high in checks:
        flag = health_flag(value, low=low, high=high)
        print(f"    [{flag:4s}] {name:40s} value={safe_scalar(value):.6g}")

    print("\n  [Gate health]")
    for idx in range(cfg.model.num_layers):
        fg_mean = safe_scalar(diag.get(f"layer{idx}_field_gate_mean", float("nan")))
        fg_std = safe_scalar(diag.get(f"layer{idx}_field_gate_std", float("nan")))
        fg_low = safe_scalar(diag.get(f"layer{idx}_field_gate_sat_low", float("nan")))
        fg_high = safe_scalar(diag.get(f"layer{idx}_field_gate_sat_high", float("nan")))
        og_mean = safe_scalar(diag.get(f"layer{idx}_out_gate_mean", float("nan")))
        og_std = safe_scalar(diag.get(f"layer{idx}_out_gate_std", float("nan")))
        og_low = safe_scalar(diag.get(f"layer{idx}_out_gate_sat_low", float("nan")))
        og_high = safe_scalar(diag.get(f"layer{idx}_out_gate_sat_high", float("nan")))
        fg_flag = "WARN" if (fg_low + fg_high) > 0.95 else "OK"
        og_flag = "WARN" if (og_low + og_high) > 0.95 else "OK"
        print(
            f"    [{fg_flag:4s}] L{idx} field_gate mean={fg_mean:.4f} std={fg_std:.4f} "
            f"sat0={100 * fg_low:.1f}% sat1={100 * fg_high:.1f}%"
        )
        print(
            f"    [{og_flag:4s}] L{idx} out_gate   mean={og_mean:.4f} std={og_std:.4f} "
            f"sat0={100 * og_low:.1f}% sat1={100 * og_high:.1f}%"
        )


def collect_gradient_health(model, min_grad_norm: float = 1e-12):
    groups = {
        "TemporalEncoder": model.temporal_enc,
        "NodeEmbedding": model.node_emb,
        "PopulationFieldMixer(shared)": model.spatial_mixer,
        "Decoder": model.decoder,
    }
    if model.flow_proj is not None:
        groups["FlowProjection"] = model.flow_proj
    for idx, layer in enumerate(model.layers):
        groups[f"FFNLayer{idx}"] = layer

    result = {}
    for name, module in groups.items():
        total_sq = 0.0
        param_sq = 0.0
        with_grad = 0
        total_trainable = 0
        finite = True
        for p in module.parameters():
            if not p.requires_grad:
                continue
            total_trainable += p.numel()
            param_sq += float(p.detach().float().pow(2).sum().item())
            if p.grad is not None:
                g = p.grad.detach().float()
                with_grad += p.numel()
                finite = finite and bool(torch.isfinite(g).all().item())
                total_sq += float(g.pow(2).sum().item())
        result[name] = {
            "grad_norm": total_sq ** 0.5,
            "param_norm": param_sq ** 0.5,
            "grad_param_ratio": (total_sq ** 0.5) / (param_sq ** 0.5 + 1e-12),
            "coverage": with_grad / max(total_trainable, 1),
            "finite": finite,
            "active": (total_sq ** 0.5) > min_grad_norm,
        }
    return result


def backward_health_check(model, loader, mean, std, device, cfg, stage="initial"):
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    x, y, tod = next(iter(loader))
    x, y, tod = x.to(device), y.to(device), tod.to(device)
    mt = torch.tensor(mean, device=device, dtype=torch.float32)
    st = torch.tensor(std, device=device, dtype=torch.float32)
    out = model(x, tod)
    loss = mae_loss(out * st + mt, y * st + mt, cfg.dataset.metric_mask_val)
    loss.backward()
    grad = collect_gradient_health(model, cfg.diagnostics.min_grad_norm)

    print(f"\n  [Backward/gradient health: {stage}] loss={loss.item():.6f}")
    for name, g in grad.items():
        flag = "OK" if (g["finite"] and g["active"]) else "WARN"
        print(
            f"    [{flag:4s}] {name:28s} grad={g['grad_norm']:.3e} "
            f"grad/param={g['grad_param_ratio']:.3e} coverage={100 * g['coverage']:.1f}%"
        )
    if stage == "initial" and cfg.model.stable_init:
        print(
            "    NOTE: stable_init zeros the final decoder weight. Before the first optimizer "
            "step, upstream gradients can legitimately be zero; re-check after epoch 1."
        )
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return grad


@torch.no_grad()
def sanity_check(model, loader, mean, std, device, cfg):
    hr("═")
    print("  SANITY CHECK — PopField")
    hr("═")
    model.eval()
    x, y, tod = next(iter(loader))
    x, y, tod = x.to(device), y.to(device), tod.to(device)

    print(f"  Input  x : shape={tuple(x.shape)}  mean={x.mean().item():.4f}  std={x.std().item():.4f}")
    print(f"  Target y : shape={tuple(y.shape)}")
    print(f"  TOD      : shape={tuple(tod.shape)}  min={tod.min().item()}  max={tod.max().item()}")

    reset_peak()
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    import time
    t0 = time.perf_counter()
    out, diag = model(x, tod, verbose=True, return_diag=True)
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    print(f"\n  Output out: shape={tuple(out.shape)}")
    print(f"  Forward time={1000 * (t1 - t0):.2f}ms")
    gpu_mem_stat("after_forward")

    mt = torch.tensor(mean, device=device, dtype=torch.float32)
    st = torch.tensor(std, device=device, dtype=torch.float32)
    pred_r = out * st + mt
    y_r = y * st + mt
    m = batch_metrics(pred_r, y_r, cfg.dataset.metric_mask_val)
    extra = f"  mask_count={m.get('mask_count', 0):.0f}" if cfg.dataset.metric_mask_val is not None else ""
    print(
        f"\n  [1 batch raw-scale] MAE={m['mae']:.4f}  "
        f"RMSE={m['rmse']:.4f}  MAPE={m['mape']:.2f}%{extra}"
    )

    print("\n  [Model]")
    print("    TemporalEncoder          = ON")
    print("    Time-of-day embedding    = ON")
    print("    Node embedding           = ON")
    print("    Independent FFN per layer= ON")
    print("    Population-field mixer   = SHARED across layers")
    print("    Adaptive graph           = OFF")
    print("    Pairwise attention       = OFF")

    print_forward_health(diag, cfg, "Initial forward module health")
    print("\n  [Selected diagnostic scalars]")
    for k, v in diag.items():
        if torch.is_tensor(v):
            print(f"    {k:46s}: {v.item():.6f}")
    hr("═")
    print()


@torch.no_grad()
def epoch_diag(model, loader, device, epoch, cfg):
    model.eval()
    x, _, tod = next(iter(loader))
    x, tod = x.to(device), tod.to(device)
    out, diag = model(x, tod, return_diag=True)
    print(f"  [Diag epoch {epoch}] pred shape={tuple(out.shape)}")
    print_forward_health(diag, cfg, f"Epoch {epoch} forward module health")
    print("\n  [Layer contribution summary]")
    for idx in range(cfg.model.num_layers):
        print(
            f"    L{idx}: FFN Δ/input={safe_scalar(diag[f'layer{idx}_ffn_change_ratio']):.4f}  "
            f"Field Δ/input={safe_scalar(diag[f'layer{idx}_spatial_change_ratio']):.4f}  "
            f"Total Δ/input={safe_scalar(diag[f'layer{idx}_total_change_ratio']):.4f}  "
            f"FieldGate={safe_scalar(diag.get(f'layer{idx}_field_gate_mean', float('nan'))):.4f}  "
            f"OutGate={safe_scalar(diag.get(f'layer{idx}_out_gate_mean', float('nan'))):.4f}"
        )
