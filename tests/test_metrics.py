import pytest

from src.utils.metrics import binary_metrics, labels_from_probabilities


def test_binary_metrics_computes_confusion_and_scores():
    metrics = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])

    assert metrics == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "accuracy": 0.5,
        "tp": 1,
        "fp": 1,
        "tn": 1,
        "fn": 1,
    }


def test_binary_metrics_uses_zero_division_safe_values():
    metrics = binary_metrics([0, 0], [0, 0])

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["accuracy"] == 1.0
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (0, 0, 2, 0)


def test_binary_metrics_rejects_non_binary_values():
    with pytest.raises(ValueError, match="binary"):
        binary_metrics([0, 2], [0, 1])


def test_labels_from_probabilities_uses_greater_than_or_equal_threshold():
    assert labels_from_probabilities([0.49, 0.5, 0.51], 0.5) == [0, 1, 1]

