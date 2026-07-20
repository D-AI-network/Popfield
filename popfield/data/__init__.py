from .grid import GridSingleTargetDataset, load_grid_data, load_grid_raw
from .pems import PEMSDataset, load_pems_data


def build_dataloaders(cfg):
    loader = cfg.dataset.loader.lower()
    if loader == "pems":
        return load_pems_data(cfg)
    if loader == "grid":
        return load_grid_data(cfg)
    raise ValueError(f"Unsupported dataset loader: {cfg.dataset.loader!r}")


__all__ = [
    "PEMSDataset",
    "load_pems_data",
    "GridSingleTargetDataset",
    "load_grid_data",
    "load_grid_raw",
    "build_dataloaders",
]
