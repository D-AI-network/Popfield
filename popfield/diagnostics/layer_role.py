from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from ..metrics import finalize_metric_accumulator, new_metric_accumulator, update_metric_accumulator
from ..utils import (
    cosine_mean,
    flatten_module_params,
    hr,
    linear_cka,
    pearson_corr_torch,
    ratio_norm,
    safe_scalar,
)


def _metric_accumulator(metric_mask_val=None):
    return new_metric_accumulator(metric_mask_val)


def _append_metrics(store, pred_r, y_r, metric_mask_val=None):
    return update_metric_accumulator(store, pred_r, y_r, metric_mask_val)


def _finalize_metrics(store):
    return finalize_metric_accumulator(store)


@torch.no_grad()
def evaluate_layer_control(
    model, loader, mean, std, device, control=None, max_batches=20, metric_mask_val=None
):
    model.eval()
    mt = torch.tensor(mean, device=device, dtype=torch.float32)
    st = torch.tensor(std, device=device, dtype=torch.float32)
    store = _metric_accumulator(metric_mask_val)
    for batch_idx, (x, y, tod) in enumerate(loader):
        if batch_idx >= max_batches:
            break
        x, y, tod = x.to(device), y.to(device), tod.to(device)
        out = model(x, tod, layer_control=control)
        _append_metrics(store, out * st + mt, y * st + mt, metric_mask_val)
    return _finalize_metrics(store)


@torch.no_grad()
def run_layer_role_diagnostics(
    model,
    loader,
    mean,
    std,
    device,
    max_batches: int = 20,
    cka_rows: int = 4096,
    metric_mask_val=None,
):
    """Diagnostic-only two-layer interventions; no retraining or parameter updates."""
    if model.num_layers != 2:
        print("\n  [Layer-role diagnostics skipped] This diagnostic requires num_layers=2.")
        return {"skipped": True, "reason": "num_layers must be 2"}

    model.eval()
    mt = torch.tensor(mean, device=device, dtype=torch.float32)
    st = torch.tensor(std, device=device, dtype=torch.float32)

    variants = {
        "full": None,
        "skip_L0_entire": {"skip_layers": {0}},
        "skip_L1_entire": {"skip_layers": {1}},
        "skip_L0_FFN": {"skip_ffn": {0}},
        "skip_L1_FFN": {"skip_ffn": {1}},
        "skip_L0_population_field": {"skip_spatial": {0}},
        "skip_L1_population_field": {"skip_spatial": {1}},
        "swap_FFN_order": {"layer_order": [1, 0]},
    }

    intervention = {
        name: evaluate_layer_control(
            model, loader, mean, std, device, control, max_batches, metric_mask_val
        )
        for name, control in variants.items()
    }

    probe_stores = {
        "before_layers": _metric_accumulator(metric_mask_val),
        "after_L0": _metric_accumulator(metric_mask_val),
        "after_L1": _metric_accumulator(metric_mask_val),
    }
    scalar_lists: Dict[str, List[float]] = {}

    def add_scalar(name: str, value) -> None:
        scalar_lists.setdefault(name, []).append(safe_scalar(value))

    for batch_idx, (x, y, tod) in enumerate(loader):
        if batch_idx >= max_batches:
            break
        x, y, tod = x.to(device), y.to(device), tod.to(device)
        _, _, states = model(x, tod, return_diag=True, return_states=True)
        x_flow = states["x_flow"]

        probe_hidden = [states["h_base"], states["h_outputs"][0], states["h_outputs"][1]]
        for key, hidden in zip(probe_stores.keys(), probe_hidden):
            probe = model.decode_hidden(hidden, x_flow)
            _append_metrics(probe_stores[key], probe * st + mt, y * st + mt, metric_mask_val)

        h0, h1 = states["h_outputs"]
        f0, f1 = states["ffn_delta"]
        s0, s1 = states["spatial_delta"]
        u0, u1 = states["total_delta"]
        p0, p1 = states["spatial_parts"]

        add_scalar("hidden_L0_L1_cosine", cosine_mean(h0, h1))
        add_scalar("hidden_L0_L1_linear_CKA", linear_cka(h0, h1, cka_rows))
        add_scalar("FFN_update_L0_L1_cosine", cosine_mean(f0, f1))
        add_scalar("population_update_L0_L1_cosine", cosine_mean(s0, s1))
        add_scalar("total_update_L0_L1_cosine", cosine_mean(u0, u1))
        add_scalar("L1_update_larger_fraction", (u1.norm(dim=-1) > u0.norm(dim=-1)).float().mean())

        win_vol = x_flow.std(dim=1, unbiased=False)
        last_abs = x_flow[:, -1, :].abs()
        last_deviation = (x_flow[:, -1, :] - x_flow[:, -1, :].mean(dim=1, keepdim=True)).abs()

        for idx, delta in enumerate([u0, u1]):
            input_h = states["layer_inputs"][idx]
            node_norm = delta.norm(dim=-1)
            mean_vec = delta.mean(dim=1, keepdim=True)
            global_alignment = F.cosine_similarity(
                delta, mean_vec.expand_as(delta), dim=-1, eps=1e-8
            ).mean()
            selectivity_cv = node_norm.std(dim=1, unbiased=False) / (node_norm.mean(dim=1) + 1e-8)
            add_scalar(f"L{idx}_total_update_ratio", ratio_norm(delta, input_h))
            add_scalar(f"L{idx}_global_update_alignment", global_alignment)
            add_scalar(f"L{idx}_node_selectivity_CV", selectivity_cv.mean())
            add_scalar(f"L{idx}_update_corr_with_volatility", pearson_corr_torch(node_norm, win_vol))
            add_scalar(f"L{idx}_update_corr_with_last_abs", pearson_corr_torch(node_norm, last_abs))
            add_scalar(f"L{idx}_update_corr_with_last_deviation", pearson_corr_torch(node_norm, last_deviation))

        if p0 is not None and p1 is not None:
            add_scalar("z_global_L0_L1_cosine", cosine_mean(p0["z_global"], p1["z_global"]))
            add_scalar("context_L0_L1_cosine", cosine_mean(p0["context"], p1["context"]))
            add_scalar("out_gate_L0_L1_cosine", cosine_mean(p0["alpha"], p1["alpha"]))

    probes = {k: _finalize_metrics(v) for k, v in probe_stores.items()}
    representation = {k: float(np.mean(v)) if v else float("nan") for k, v in scalar_lists.items()}

    w0 = flatten_module_params(model.layers[0])
    w1 = flatten_module_params(model.layers[1])
    n = min(w0.numel(), w1.numel())
    param_cos = F.cosine_similarity(w0[:n].unsqueeze(0), w1[:n].unsqueeze(0), dim=-1).item()
    param_distance_ratio = ((w0[:n] - w1[:n]).norm() / (w0[:n].norm() + 1e-8)).item()
    parameters = {
        "FFN_parameter_cosine": float(param_cos),
        "FFN_parameter_distance_over_L0_norm": float(param_distance_ratio),
    }

    full_mae = intervention["full"]["mae"]
    full_rmse = intervention["full"]["rmse"]
    full_mape = intervention["full"]["mape"]
    deltas = {
        name: {
            "delta_MAE_vs_full": metrics["mae"] - full_mae,
            "delta_RMSE_vs_full": metrics["rmse"] - full_rmse,
            "delta_MAPE_vs_full": metrics["mape"] - full_mape,
        }
        for name, metrics in intervention.items()
        if name != "full"
    }

    l0_ratio = representation.get("L0_total_update_ratio", float("nan"))
    l1_ratio = representation.get("L1_total_update_ratio", float("nan"))
    l0_align = representation.get("L0_global_update_alignment", float("nan"))
    l1_align = representation.get("L1_global_update_alignment", float("nan"))
    l0_sel = representation.get("L0_node_selectivity_CV", float("nan"))
    l1_sel = representation.get("L1_node_selectivity_CV", float("nan"))

    inferred_roles = {
        "L0": "undetermined",
        "L1": "undetermined",
        "basis": (
            "coarse/global if update magnitude and cross-node alignment are larger; "
            "refinement if update magnitude is smaller and node selectivity is larger"
        ),
    }
    if np.isfinite(l0_ratio + l1_ratio + l0_align + l1_align + l0_sel + l1_sel):
        if l0_ratio >= l1_ratio and l0_align >= l1_align:
            inferred_roles["L0"] = "coarse/global integration candidate"
        elif l0_sel > l1_sel:
            inferred_roles["L0"] = "node-selective refinement candidate"
        else:
            inferred_roles["L0"] = "mixed transformation"

        if l1_ratio <= l0_ratio and l1_sel >= l0_sel:
            inferred_roles["L1"] = "node-wise refinement candidate"
        elif l1_align > l0_align:
            inferred_roles["L1"] = "second global integration candidate"
        else:
            inferred_roles["L1"] = "mixed transformation"

    result = {
        "num_batches": int(max_batches),
        "intervention_metrics": intervention,
        "intervention_delta_vs_full": deltas,
        "shared_decoder_probes": probes,
        "representation_metrics": representation,
        "parameter_metrics": parameters,
        "inferred_roles": inferred_roles,
        "important_caveat": (
            "The FFN modules are layer-specific, but the population-field mixer parameters are shared. "
            "Different layer roles therefore arise from different incoming hidden states and FFNs, "
            "not from independently parameterized population-field mixers."
        ),
    }

    hr("═")
    print("  FINAL TWO-LAYER ROLE DIAGNOSTICS")
    hr("═")
    print("  A. Counterfactual intervention (positive ΔMAE means the removed/reordered part was useful)")
    print(f"    {'Variant':28s} {'MAE':>9s} {'ΔMAE':>9s} {'RMSE':>9s} {'ΔRMSE':>9s}")
    for name, metrics in intervention.items():
        d_mae = metrics["mae"] - full_mae
        d_rmse = metrics["rmse"] - full_rmse
        print(f"    {name:28s} {metrics['mae']:9.4f} {d_mae:9.4f} {metrics['rmse']:9.4f} {d_rmse:9.4f}")

    print("\n  B. Shared-decoder representation probes")
    for name, metrics in probes.items():
        print(f"    {name:16s}: MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} MAPE={metrics['mape']:.2f}%")

    print("\n  C. Layer complementarity / redundancy")
    for key in [
        "hidden_L0_L1_cosine",
        "hidden_L0_L1_linear_CKA",
        "FFN_update_L0_L1_cosine",
        "population_update_L0_L1_cosine",
        "total_update_L0_L1_cosine",
        "z_global_L0_L1_cosine",
        "context_L0_L1_cosine",
        "out_gate_L0_L1_cosine",
        "L1_update_larger_fraction",
    ]:
        if key in representation:
            print(f"    {key:40s}: {representation[key]:.6f}")

    print("\n  D. Per-layer update role evidence")
    for idx in range(2):
        print(
            f"    L{idx}: total_ratio={representation.get(f'L{idx}_total_update_ratio', float('nan')):.4f}  "
            f"global_align={representation.get(f'L{idx}_global_update_alignment', float('nan')):.4f}  "
            f"selectivity_CV={representation.get(f'L{idx}_node_selectivity_CV', float('nan')):.4f}  "
            f"corr(vol)={representation.get(f'L{idx}_update_corr_with_volatility', float('nan')):.4f}  "
            f"corr(node_dev)={representation.get(f'L{idx}_update_corr_with_last_deviation', float('nan')):.4f}"
        )

    print("\n  E. FFN parameter separation")
    print(f"    FFN parameter cosine              : {parameters['FFN_parameter_cosine']:.6f}")
    print(f"    FFN distance / L0 parameter norm  : {parameters['FFN_parameter_distance_over_L0_norm']:.6f}")

    print("\n  F. Evidence-based role hypothesis")
    print(f"    L0: {inferred_roles['L0']}")
    print(f"    L1: {inferred_roles['L1']}")
    print("    Caveat: the population-field mixer itself is shared across both positions.")
    hr("═")
    return result
