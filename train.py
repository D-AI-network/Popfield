from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from popfield import PopField, load_config
from popfield.data import build_dataloaders
from popfield.diagnostics import (
    backward_health_check,
    epoch_diag,
    run_layer_role_diagnostics,
    sanity_check,
)
from popfield.engine import evaluate, measure_inference_time, train_epoch
from popfield.utils import count_params, gpu_mem_stat, hr, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train PopField on PeMS or grid mobility datasets.")
    parser.add_argument("--config", type=str, required=True, help="Path to a YAML config file.")
    parser.add_argument("--data_path", type=str, default=None, help="Optional dataset path override.")
    parser.add_argument("--save_dir", type=str, default=None, help="Optional output directory override.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--target", choices=["inflow", "outflow"], default=None, help="Grid target override.")
    parser.add_argument("--metric_mask_val", type=float, default=None, help="Grid metric threshold override.")
    parser.add_argument("--no_role_diag", action="store_true", help="Disable final two-layer diagnostics.")
    return parser.parse_args()


def apply_overrides(cfg, args):
    if args.data_path is not None:
        cfg.dataset.data_path = str(Path(args.data_path).expanduser().resolve())
    if args.save_dir is not None:
        cfg.output.save_dir = str(Path(args.save_dir).expanduser().resolve())
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.device is not None:
        cfg.train.device = args.device
    if args.target is not None:
        if not cfg.is_grid:
            raise ValueError("--target is only valid for grid configs.")
        cfg.dataset.target_name = args.target
        cfg.dataset.target_index = 0 if args.target == "inflow" else 1
    if args.metric_mask_val is not None:
        if not cfg.is_grid:
            raise ValueError("--metric_mask_val is only valid for grid configs.")
        cfg.dataset.metric_mask_val = float(args.metric_mask_val)
    if args.no_role_diag:
        cfg.diagnostics.run_layer_role_diag = False
    return cfg


def main():
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    set_seed(cfg.train.seed)
    device = cfg.device

    hr("═")
    print("  PopField — Graph-Free Population-Field Spatiotemporal Forecasting")
    hr("═")
    print(f"  Dataset : {cfg.dataset.name}")
    print(f"  Device  : {device}")
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        print(f"  GPU     : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(
        f"  Setting : IN_FEAT={cfg.dataset.in_feat}  D_MODEL={cfg.model.d_model}  "
        f"NUM_LAYERS={cfg.model.num_layers}  IN/OUT={cfg.dataset.input_len}/{cfg.dataset.output_len}"
    )
    if cfg.model.num_layers != 2 and cfg.diagnostics.run_layer_role_diag:
        print("  [WARN] Layer-role diagnostics require exactly 2 layers and will be skipped.")
    hr()

    dl_tr, dl_val, dl_te, mean, std = build_dataloaders(cfg)
    model = PopField.from_config(cfg).to(device)
    params = count_params(model)

    print(f"\n  Parameters: {params:,}")
    modules = [
        ("FlowProjection", model.flow_proj),
        ("TemporalEncoder", model.temporal_enc),
        ("NodeEmbedding", model.node_emb),
        ("FFNFusionLayers", model.layers),
        ("PopulationFieldMixer(shared)", model.spatial_mixer),
        ("Decoder", model.decoder),
    ]
    for name, mod in modules:
        n = count_params(mod) if mod is not None else 0
        ratio = 100 * n / params if params > 0 else 0
        print(f"    {name:30s}: {n:>10,}  ({ratio:5.1f}%)")

    hr()
    sanity_check(model, dl_tr, mean, std, device, cfg)
    backward_health_check(model, dl_tr, mean, std, device, cfg, stage="initial")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.train.lr_factor,
        patience=cfg.train.lr_patience,
    )

    best_val_mae = float("inf")
    best_state = None
    best_epoch = None
    no_improve = 0

    hr("═")
    print(f"  {'Ep':>4} {'TrMAE':>8} {'VlMAE':>8} {'VlRMSE':>8} {'VlMAPE':>8}  {'LR':>9}")
    hr("═")

    for epoch in range(1, cfg.train.epochs + 1):
        tr_mae = train_epoch(
            model,
            dl_tr,
            optimizer,
            mean,
            std,
            device,
            clip_grad=cfg.train.clip_grad,
            metric_mask_val=cfg.dataset.metric_mask_val,
        )
        val = evaluate(model, dl_val, mean, std, device, cfg.dataset.metric_mask_val)
        scheduler.step(val["mae"])
        lr_now = optimizer.param_groups[0]["lr"]

        if val["mae"] < best_val_mae:
            best_val_mae = val["mae"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            tag = " ★"
        else:
            no_improve += 1
            tag = ""

        print(
            f"  {epoch:>4d} {tr_mae:>8.4f} {val['mae']:>8.4f} "
            f"{val['rmse']:>8.4f} {val['mape']:>7.2f}%  {lr_now:.2e}{tag}"
        )

        if epoch % cfg.diagnostics.interval == 0 or epoch == 1:
            epoch_diag(model, dl_val, device, epoch, cfg)
            backward_health_check(model, dl_val, mean, std, device, cfg, stage=f"epoch_{epoch}")

        if no_improve >= cfg.train.patience:
            print(f"\n  [Early Stop] epoch={epoch}  best_val_MAE={best_val_mae:.4f}")
            break

    if best_state is None:
        raise RuntimeError("No valid best_state was saved.")

    model.load_state_dict(best_state)
    test = evaluate(model, dl_te, mean, std, device, cfg.dataset.metric_mask_val)
    inf_time = measure_inference_time(model, dl_te, device)

    hr("═")
    print("  [FINAL TEST RESULT]")
    task_text = (
        f"{cfg.dataset.target_name} next {cfg.dataset.interval_text}" if cfg.is_grid else "12-step traffic flow"
    )
    print(f"  Task={task_text}")
    print(f"  MAE={test['mae']:.4f}  RMSE={test['rmse']:.4f}  MAPE={test['mape']:.2f}%")
    if "mask_count" in test:
        print(f"  mask_count={test['mask_count']:.0f}  threshold={cfg.dataset.metric_mask_val:g}")
    print(f"  params={params:,}  inference={inf_time:.2f}ms/batch")
    gpu_mem_stat("final")
    hr("═")

    role_diag = None
    if cfg.diagnostics.run_layer_role_diag:
        role_loader = dl_te if cfg.diagnostics.role_diag_split == "test" else dl_val
        role_diag = run_layer_role_diagnostics(
            model,
            role_loader,
            mean,
            std,
            device,
            max_batches=cfg.diagnostics.role_diag_batches,
            cka_rows=cfg.diagnostics.role_diag_cka_rows,
            metric_mask_val=cfg.dataset.metric_mask_val,
        )

    save_dir = Path(cfg.output.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_dir / "best_model.pt"
    result_path = save_dir / "metrics.json"
    config_snapshot_path = save_dir / "config_resolved.json"
    role_path = save_dir / "layer_role.json"

    config_dict = cfg.to_dict()
    result = {
        "dataset": cfg.dataset.name,
        "model": "PopField",
        "best_epoch": best_epoch,
        "best_val_mae": float(best_val_mae),
        "target": cfg.dataset.target_name,
        "interval": cfg.dataset.interval_text,
        "metric_mask_val": cfg.dataset.metric_mask_val,
        "mae": float(test["mae"]),
        "rmse": float(test["rmse"]),
        "mape": float(test["mape"]),
        "params": int(params),
        "inference_ms_per_batch": float(inf_time),
        "checkpoint": str(checkpoint_path),
        "layer_role_path": str(role_path) if role_diag is not None else None,
    }

    torch.save(
        {
            "model_state": best_state,
            "mean": float(mean),
            "std": float(std),
            "target_mean": float(mean),
            "target_std": float(std),
            "test": result,
            "cfg": config_dict,
            "layer_role_diagnostics": role_diag,
        },
        checkpoint_path,
    )

    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with config_snapshot_path.open("w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
    if role_diag is not None:
        with role_path.open("w", encoding="utf-8") as f:
            json.dump(role_diag, f, indent=2, ensure_ascii=False)

    print(f"  [Saved checkpoint] {checkpoint_path}")
    print(f"  [Saved metrics]    {result_path}")
    print(f"  [Saved config]     {config_snapshot_path}")
    if role_diag is not None:
        print(f"  [Saved layer role] {role_path}")


if __name__ == "__main__":
    main()
