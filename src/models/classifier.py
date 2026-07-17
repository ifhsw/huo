"""Auxiliary image-level classifier, focal loss, training, and inference."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.utils.data import (
    FireImageDataset,
    build_classification_transforms,
    load_image_labels,
)
from src.utils.metrics import binary_metrics
from src.utils.reproducibility import make_grad_scaler, resolve_device, seed_everything


class BinaryFocalLoss(nn.Module):
    """Binary focal loss with optional positive-class weighting."""

    def __init__(self, gamma: float = 2.0, pos_weight: float | None = None) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        self.gamma = float(gamma)
        weight = None if pos_weight is None else torch.as_tensor(float(pos_weight))
        self.register_buffer("pos_weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        logits = logits.reshape_as(targets)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        probabilities = torch.sigmoid(logits)
        probability_true_class = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
        return (((1.0 - probability_true_class) ** self.gamma) * bce).mean()


class InferenceImageDataset:
    """Pickle-safe path dataset for Windows DataLoader workers."""

    def __init__(self, image_paths: Sequence[str | Path], transform: Any) -> None:
        self.image_paths = [Path(path) for path in image_paths]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        from PIL import Image, ImageOps

        path = self.image_paths[index]
        try:
            with Image.open(path) as image:
                return self.transform(ImageOps.exif_transpose(image).convert("RGB")), index
        except Exception as exc:
            raise RuntimeError(f"failed to read image: {path}") from exc


def build_classifier(
    architecture: str = "efficientnet_b0", pretrained: bool = True, dropout: float = 0.3
) -> nn.Module:
    """Build a supported torchvision model with one binary logit output."""
    if architecture != "efficientnet_b0":
        raise ValueError("supported classifier architecture: efficientnet_b0")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    input_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(input_features, 1))
    model._fire_architecture = architecture
    model._fire_dropout = float(dropout)
    return model


def save_classifier_checkpoint(
    path: str | Path,
    model: nn.Module,
    metadata: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> Path:
    """Save model state and self-describing architecture metadata."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": getattr(model, "_fire_architecture", "efficientnet_b0"),
        "dropout": float(getattr(model, "_fire_dropout", 0.3)),
        "model_state": model.state_dict(),
        "metadata": dict(metadata),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)
    return destination


def load_classifier_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Restore a classifier checkpoint without downloading pretrained weights."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"classifier checkpoint not found: {source}")
    checkpoint = torch.load(source, map_location=device, weights_only=False)
    for key in ("architecture", "dropout", "model_state", "metadata"):
        if key not in checkpoint:
            raise ValueError(f"invalid classifier checkpoint, missing: {key}")
    model = build_classifier(
        str(checkpoint["architecture"]), pretrained=False, dropout=float(checkpoint["dropout"])
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, dict(checkpoint["metadata"])


def _epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: Any,
    grad_clip: float,
) -> tuple[float, dict[str, float | int]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    probabilities: list[float] = []
    targets_all: list[int] = []
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        autocast_enabled = device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            logits = model(images).flatten()
            loss = criterion(logits, targets)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.detach()) * targets.shape[0]
        probabilities.extend(torch.sigmoid(logits.detach()).cpu().tolist())
        targets_all.extend(targets.detach().cpu().to(torch.int64).tolist())
    predictions = [int(value >= 0.5) for value in probabilities]
    metrics = binary_metrics(targets_all, predictions)
    return total_loss / len(loader.dataset), metrics


def _manifest_filenames(manifest_path: str | Path) -> tuple[list[str], list[str]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(manifest.get("train"), list) or not isinstance(manifest.get("val"), list):
        raise ValueError("split manifest must contain train and val filename lists")
    return list(manifest["train"]), list(manifest["val"])


def train_classifier(config: Mapping[str, Any], resume: bool = False) -> dict[str, Any]:
    """Train the image-level auxiliary branch with early stopping and CSV logs."""
    classifier_config = config["classifier"]
    training_config = config["training"]
    data_config = config["data"]
    seed = int(training_config.get("seed", 42))
    seed_everything(seed, bool(training_config.get("deterministic", True)))
    device = torch.device(resolve_device(training_config.get("device", "auto")))

    labels = load_image_labels(data_config["train_image_labels"])
    train_names, val_names = _manifest_filenames(data_config["split_manifest"])
    image_size = int(classifier_config.get("image_size", 224))
    train_transform = build_classification_transforms(
        image_size,
        training=True,
        autocontrast_probability=float(classifier_config.get("autocontrast_probability", 0.35)),
    )
    val_transform = build_classification_transforms(image_size, training=False)
    train_dataset = FireImageDataset(data_config["train_images"], labels, train_names, train_transform)
    val_dataset = FireImageDataset(data_config["train_images"], labels, val_names, val_transform)
    loader_options = {
        "batch_size": int(classifier_config.get("batch", 32)),
        "num_workers": int(classifier_config.get("workers", 4)),
        "pin_memory": device.type == "cuda",
    }
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    run_dir = (
        Path(training_config["runs_dir"])
        / "classify"
        / str(classifier_config.get("run_name", "image_fire"))
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    architecture = str(classifier_config.get("architecture", "efficientnet_b0"))
    dropout = float(classifier_config.get("dropout", 0.3))
    start_epoch = 0
    best_f1 = -1.0
    model = build_classifier(
        architecture, bool(classifier_config.get("pretrained", True)), dropout
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(classifier_config.get("learning_rate", 3e-4)),
        weight_decay=float(classifier_config.get("weight_decay", 1e-4)),
    )
    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        metadata = checkpoint.get("metadata", {})
        start_epoch = int(metadata.get("epoch", -1)) + 1
        best_f1 = float(metadata.get("best_f1", -1.0))

    epochs = int(classifier_config.get("epochs", 50))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - start_epoch)
    )
    positives = sum(labels[name] for name in train_names)
    negatives = len(train_names) - positives
    pos_weight = min(4.0, max(0.25, negatives / max(positives, 1)))
    criterion = BinaryFocalLoss(
        gamma=float(classifier_config.get("focal_gamma", 2.0)), pos_weight=pos_weight
    ).to(device)
    scaler = make_grad_scaler(torch, enabled=device.type == "cuda")
    patience = int(classifier_config.get("patience", 10))
    epochs_without_improvement = 0
    csv_path = run_dir / "metrics.csv"
    write_header = not csv_path.exists() or not resume
    log_stream = csv_path.open("a" if resume else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(
        log_stream,
        fieldnames=[
            "epoch",
            "train_loss",
            "val_loss",
            "precision",
            "recall",
            "f1",
            "accuracy",
            "learning_rate",
            "seconds",
        ],
    )
    if write_header:
        writer.writeheader()
    try:
        for epoch_index in range(start_epoch, epochs):
            started = time.perf_counter()
            train_loss, _ = _epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer,
                scaler,
                float(classifier_config.get("grad_clip", 5.0)),
            )
            with torch.no_grad():
                val_loss, val_metrics = _epoch(
                    model, val_loader, criterion, device, None, scaler, 0.0
                )
            scheduler.step()
            row = {
                "epoch": epoch_index,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1": val_metrics["f1"],
                "accuracy": val_metrics["accuracy"],
                "learning_rate": scheduler.get_last_lr()[0],
                "seconds": time.perf_counter() - started,
            }
            writer.writerow(row)
            log_stream.flush()
            improved = float(val_metrics["f1"]) > best_f1
            if improved:
                best_f1 = float(val_metrics["f1"])
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            metadata = {
                "epoch": epoch_index,
                "best_f1": best_f1,
                "image_size": image_size,
                "class_names": ["no_fire", "fire"],
                "val_metrics": val_metrics,
            }
            save_classifier_checkpoint(last_path, model, metadata, optimizer)
            if improved:
                save_classifier_checkpoint(best_path, model, metadata)
            if epochs_without_improvement >= patience:
                break
    finally:
        log_stream.close()
    return {
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_f1": best_f1,
        "run_dir": str(run_dir),
    }


@torch.inference_mode()
def predict_classifier(
    model: nn.Module,
    image_paths: Sequence[str | Path],
    image_size: int,
    device: str | torch.device,
    batch_size: int = 32,
    workers: int = 0,
) -> list[float]:
    """Predict fire probabilities for paths in the provided order."""
    transform = build_classification_transforms(image_size, training=False)
    loader = DataLoader(
        InferenceImageDataset(image_paths, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )
    target_device = torch.device(device)
    model.to(target_device).eval()
    probabilities = np.zeros(len(image_paths), dtype=np.float64)
    for images, indices in loader:
        logits = model(images.to(target_device)).flatten()
        probabilities[indices.numpy()] = torch.sigmoid(logits).cpu().numpy()
    return probabilities.tolist()
