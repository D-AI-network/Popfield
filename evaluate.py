from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from popfield import PopField, load_config
from popfield.data import build_dataloaders
from popfield.engine import evaluate, measure_inference_time
from popfield.utils import count_params, hr, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained PopField checkpoint.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--target", choices=["inflow", "outflow"], default=None)
    parser.add_argument("--metric_mask_val", type=float, default=None)
    return parser.parse_args()


def _restore_grid_protocol_from_checkpoint(cfg, checkpoint, args):
    if not cfg.is_grid:
        return
    saved_dataset = checkpoint.get("cfg", {}).get("dataset", {})

    target = args.target or saved_dataset.get("target_name")
    if target in {"inflow", "outflow"}:
        cfg.dataset.target_name = target
        cfg.dataset.target_index = 0 if target == "inflow" else 1

    if args.metric_mask_val is not None:
        cfg.dataset.metric_mask_val = float(args.metric_mask_val)
    elif saved_dataset.get("metric_mask_val") is not None:
        cfg.dataset.metric_mask_val = float(saved_dataset["metric_mask_val"])


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.data_path is not None:
        cfg.dataset.data_path = str(Path(args.data_path).expanduser().resolve())
    if args.device is not None:
        cfg.train.device = args.device

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    _restore_grid_protocol_from_checkpoint(cfg, checkpoint, args)

    set_seed(cfg.train.seed)
    device = cfg.device
    _, _, dl_te, mean, std = build_dataloaders(cfg)

    model = PopField.from_config(cfg)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device)

    # Prefer normalization saved with the checkpoint for exact reproduction.
    mean = float(checkpoint.get("mean", checkpoint.get("target_mean", mean)))
    std = float(checkpoint.get("std", checkpoint.get("target_std", std)))

    metrics = evaluate(model, dl_te, mean, std, device, cfg.dataset.metric_mask_val)
    inf_time = measure_inference_time(model, dl_te, device)
    metrics["params"] = count_params(model)
    metrics["inference_ms_per_batch"] = inf_time

    hr("═")
    print(f"Dataset: {cfg.dataset.name}")
    if cfg.is_grid:
        print(
            f"Target: {cfg.dataset.target_name} | next {cfg.dataset.interval_text} | "
            f"mask true >= {cfg.dataset.metric_mask_val:g}"
        )
    print(json.dumps(metrics, indent=2))
    hr("═")


if __name__ == "__main__":
    main()
