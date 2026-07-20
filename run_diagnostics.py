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

    _, dl_val, dl_te, mean, std = build_dataloaders(cfg)
    checkpoint = torch.load(Path(args.checkpoint).expanduser().resolve(), map_location="cpu")
    model = PopField.from_config(cfg)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device)
    mean = float(checkpoint.get("mean", mean))
    std = float(checkpoint.get("std", std))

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
    )

    output = Path(args.output) if args.output else Path(cfg.output.save_dir) / "layer_role_posthoc.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {output}")


if __name__ == "__main__":
    main()
