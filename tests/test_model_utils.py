"""Unit tests for model utilities, preprocessing, and uncertainty gating."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from utils.config import SUPPORTED_CLASSES
from utils.model_utils import (
    check_image_visual_variance,
    interpret_prediction,
    is_model_ready,
    parse_class_label,
    preprocess_image_for_mobilenet,
    validate_and_open_image,
)


def test_parse_class_label() -> None:
    assert parse_class_label("fresh_apple") == ("Apple", "Fresh-looking")
    assert parse_class_label("rotten_banana") == ("Banana", "Spoiled-looking")
    assert parse_class_label("fresh_orange") == ("Orange", "Fresh-looking")


def test_missing_model_reported_gracefully(tmp_path: Path) -> None:
    ready, msg = is_model_ready(tmp_path / "missing.keras", tmp_path / "missing.json")
    assert ready is False
    assert "not found" in msg.lower()


def test_preprocess_range_and_shape() -> None:
    img = Image.new("RGB", (240, 180), color=(255, 0, 128))
    tensor = preprocess_image_for_mobilenet(img, target_size=(160, 160))
    assert tensor.shape == (1, 160, 160, 3)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= -1.0 and float(tensor.max()) <= 1.0


def test_validate_and_open_rejects_corrupt_file() -> None:
    with pytest.raises(ValueError, match="valid image"):
        validate_and_open_image(BytesIO(b"not an image"))


def test_blank_image_detected() -> None:
    blank = Image.new("RGB", (160, 160), color=(255, 255, 255))
    assert check_image_visual_variance(blank) is False


def test_confident_vs_uncertain_interpretation() -> None:
    confident = np.array([0.94, 0.01, 0.01, 0.02, 0.01, 0.01])
    res_ok = interpret_prediction(confident, SUPPORTED_CLASSES, confidence_threshold=0.65)
    assert res_ok["is_uncertain"] is False
    assert res_ok["food_category"] == "Apple"
    assert res_ok["freshness_status"] == "Fresh-looking"

    ambiguous = np.array([0.22, 0.18, 0.16, 0.16, 0.15, 0.13])
    res_unc = interpret_prediction(ambiguous, SUPPORTED_CLASSES, confidence_threshold=0.65)
    assert res_unc["is_uncertain"] is True
    assert res_unc["predicted_class"] is None
    assert "Uncertain" in res_unc["freshness_status"]
