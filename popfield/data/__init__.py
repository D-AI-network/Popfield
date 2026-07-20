from .pems import PEMSDataset, load_pems_data


def build_dataloaders(cfg):
    loader = cfg.dataset.loader.lower()
    if loader == "pems":
        return load_pems_data(cfg)
    raise ValueError(
        f"Unsupported dataset loader: {cfg.dataset.loader!r}. "
        "Add an exact loader implementation under popfield/data/ before using a new benchmark."
    )


__all__ = ["PEMSDataset", "load_pems_data", "build_dataloaders"]
