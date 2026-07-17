import numpy as np
import pytest

from src.models.fusion import calibrate_fusion, fuse_probabilities


def test_fuse_probabilities_respects_detector_and_classifier_endpoints():
    assert fuse_probabilities([0.8], [0.2], alpha=1.0)[0] == pytest.approx(0.8)
    assert fuse_probabilities([0.8], [0.2], alpha=0.0)[0] == pytest.approx(0.2)


def test_fuse_probabilities_clips_exact_zero_and_one():
    fused = fuse_probabilities([0.0, 1.0], [0.0, 1.0], alpha=0.5)

    assert np.isfinite(fused).all()
    assert 0.0 < fused[0] < fused[1] < 1.0


def test_fuse_probabilities_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same shape"):
        fuse_probabilities([0.2], [0.2, 0.3], alpha=0.5)


def test_calibration_selects_best_f1_threshold():
    result = calibrate_fusion(
        [0.9, 0.8, 0.3, 0.1],
        [0.9, 0.7, 0.4, 0.1],
        [1, 1, 0, 0],
        alphas=[0.0, 0.5, 1.0],
        thresholds=[0.2, 0.5, 0.85],
    )

    assert result["metrics"]["f1"] == 1.0
    assert result["threshold"] == 0.5


def test_calibration_tie_prefers_threshold_closest_to_half():
    result = calibrate_fusion(
        [0.9, 0.1],
        [0.9, 0.1],
        [1, 0],
        alphas=[0.5],
        thresholds=[0.3, 0.5],
    )

    assert result["threshold"] == 0.5


def test_precision_at_recall_respects_minimum_recall():
    result = calibrate_fusion(
        [0.9, 0.7, 0.6, 0.2],
        [0.9, 0.7, 0.6, 0.2],
        [1, 1, 0, 0],
        alphas=[0.5],
        thresholds=[0.65, 0.8],
        objective="precision_at_recall",
        minimum_recall=1.0,
    )

    assert result["threshold"] == 0.65
    assert result["metrics"]["recall"] == 1.0
