"""Config and device helpers shared by training, evaluation and serving."""
from __future__ import annotations

import os
import pathlib

import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_config(path: str | os.PathLike = ROOT / "configs" / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def artifacts_dir(cfg: dict) -> pathlib.Path:
    return ROOT / cfg["artifacts_dir"]


def get_device() -> torch.device:
    """DEVICE env var if set, otherwise CUDA, then Apple MPS, then CPU."""
    if os.environ.get("DEVICE"):
        return torch.device(os.environ["DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
