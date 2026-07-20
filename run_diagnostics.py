from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from popfield import PopField, load_config
from popfield.data import build_dataloaders
from popfield.diagnostics import run_layer_role_diagnostics
from popfield.utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Run post-hoc two-layer PopField diagnostics.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", choices=["val", "test"], default=None)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--target", choices=["inflow", "outflow"], default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.data_path is not None:
        cfg.dataset.data_path = str(Path(args.data_path).expanduser().resolve())
    if args.device is not None:
        cfg.train.device = args.device

    checkpoint = torch.load(Path(args.checkpoint).expanduser().resolve(), map_location="cpu")
    if cfg.is_grid:
        saved_dataset = checkpoint.get("cfg", {}).get("dataset", {})
        target = args.target or saved_dataset.get("target_name")
        if target in {"inflow", "outflow"}:
            cfg.dataset.target_name = target
            cfg.dataset.target_index = 0 if target == "inflow" else 1
        if saved_dataset.get("metric_mask_val") is not None:
            cfg.dataset.metric_mask_val = float(saved_dataset["metric_mask_val"])

    set_seed(cfg.train.seed)
    device = cfg.device
    _, dl_val, dl_te, mean, std = build_dataloaders(cfg)

    model = PopField.from_config(cfg)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device)
    mean = float(checkpoint.get("mean", checkpoint.get("target_mean", mean)))
    std = float(checkpoint.get("std", checkpoint.get("target_std", std)))

    split = args.split or cfg.diagnostics.role_diag_split
    loader = dl_te if split == "test" else dl_val
    max_batches = args.max_batches or cfg.diagnostics.role_diag_batches
    result = run_layer_role_diagnostics(
        model,
        loader,
        mean,
        std,
        device,
        max_batches=max_batches,
        cka_rows=cfg.diagnostics.role_diag_cka_rows,
        metric_mask_val=cfg.dataset.metric_mask_val,
    )

    output = Path(args.output) if args.output else Path(cfg.output.save_dir) / "layer_role_posthoc.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {output}")


if __name__ == "__main__":
    main()
