"""Reproducibility and runtime metadata helpers."""

from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch when it is installed."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str | int | None = "auto") -> str:
    """Resolve the project's device setting to a PyTorch-compatible string."""
    if requested not in (None, "auto"):
        return str(requested)
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def make_grad_scaler(torch_module: Any, enabled: bool):
    """Construct GradScaler across PyTorch 2.2 legacy and newer unified APIs."""
    try:
        return torch_module.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch_module.cuda.amp.GradScaler(enabled=enabled)


def runtime_metadata() -> dict[str, Any]:
    """Collect lightweight environment metadata without requiring ML packages."""
    metadata: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for package_name in ("torch", "torchvision", "ultralytics"):
        try:
            package = __import__(package_name)
            metadata[package_name] = getattr(package, "__version__", "unknown")
        except ImportError:
            metadata[package_name] = None
    return metadata


def write_run_metadata(path: str | Path, config: dict[str, Any]) -> Path:
    """Persist resolved config and environment details for a run."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps({"config": config, "runtime": runtime_metadata()}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return destination
