from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.models.classifier import (
    BinaryFocalLoss,
    build_classifier,
    load_classifier_checkpoint,
    save_classifier_checkpoint,
)


def test_binary_focal_loss_penalizes_wrong_confident_prediction_more():
    loss = BinaryFocalLoss(gamma=2.0)

    correct = loss(torch.tensor([5.0]), torch.tensor([1.0]))
    wrong = loss(torch.tensor([-5.0]), torch.tensor([1.0]))

    assert wrong > correct


def test_binary_focal_loss_supports_positive_weight():
    unweighted = BinaryFocalLoss(gamma=0.0)(torch.tensor([0.0]), torch.tensor([1.0]))
    weighted = BinaryFocalLoss(gamma=0.0, pos_weight=2.0)(
        torch.tensor([0.0]), torch.tensor([1.0])
    )

    assert weighted.item() == pytest.approx(unweighted.item() * 2)


def test_classifier_checkpoint_round_trip(tmp_path: Path):
    model = build_classifier("efficientnet_b0", pretrained=False, dropout=0.2)
    path = tmp_path / "best.pt"
    save_classifier_checkpoint(path, model, {"epoch": 1, "best_f1": 0.7})

    restored, metadata = load_classifier_checkpoint(path, device="cpu")

    assert metadata["best_f1"] == 0.7
    assert restored._fire_architecture == "efficientnet_b0"
    assert restored._fire_dropout == 0.2
