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
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.data_path is not None:
        cfg.dataset.data_path = str(Path(args.data_path).expanduser().resolve())
    if args.device is not None:
        cfg.train.device = args.device

    set_seed(cfg.train.seed)
    device = cfg.device
    _, _, dl_te, mean, std = build_dataloaders(cfg)

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    model = PopField.from_config(cfg)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device)

    # Prefer normalization saved with the checkpoint for exact reproduction.
    mean = float(checkpoint.get("mean", mean))
    std = float(checkpoint.get("std", std))

    metrics = evaluate(model, dl_te, mean, std, device)
    inf_time = measure_inference_time(model, dl_te, device)
    metrics["params"] = count_params(model)
    metrics["inference_ms_per_batch"] = inf_time

    hr("═")
    print(f"Dataset: {cfg.dataset.name}")
    print(json.dumps(metrics, indent=2))
    hr("═")


if __name__ == "__main__":
    main()
