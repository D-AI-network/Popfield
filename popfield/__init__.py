"""PopField: graph-free spatiotemporal forecasting via population-field interaction."""

from .model import PopField
from .config import ExperimentConfig, load_config

__all__ = ["PopField", "ExperimentConfig", "load_config"]
