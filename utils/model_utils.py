"""Real TensorFlow/Keras MobileNetV2 inference helpers for FoodGuard AI.

Design principles:
  - Lazy TensorFlow import so non-AI pages load quickly on low-RAM laptops.
  - Strictly NO simulated predictions or fake confidence scores.
  - Honest uncertainty handling via confidence threshold AND normalized Shannon
    entropy so unsupported or ambiguous images are flagged instead of forced.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.config import (
    CLASS_NAMES_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_ENTROPY_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    METRICS_PATH,
    MODEL_PATH,
)


def parse_class_label(raw_label: str) -> tuple[str, str]:
    """Convert a class label like 'fresh_apple' into ('Apple', 'Fresh-looking')."""
    label = (raw_label or "").strip().lower()
    aliases = {"apple": "fresh_apple", "banana": "fresh_banana", "orange": "fresh_orange", "rottenapples": "rotten_apple", "rottenbanana": "rotten_banana", "rottenoranges": "rotten_orange"}
    label = aliases.get(label, label)
    if "_" in label:
        freshness_raw, food_raw = label.split("_", 1)
    else:
        freshness_raw, food_raw = "unknown", label

    food_name = food_raw.replace("_", " ").strip().title() or "Unknown"

    if freshness_raw in {"fresh", "good"}:
        freshness_label = "Fresh-looking"
    elif freshness_raw in {"rotten", "stale", "spoiled", "bad"}:
        freshness_label = "Spoiled-looking"
    elif freshness_raw in {"normal", "moderate", "ripe"}:
        freshness_label = "Moderate / Consume Soon"
    else:
        freshness_label = freshness_raw.title() or "Unknown"

    return food_name, freshness_label


def is_model_ready(
    model_path: Path = MODEL_PATH,
    class_names_path: Path = CLASS_NAMES_PATH,
) -> tuple[bool, str]:
    """Check whether both the trained Keras model and class mapping exist."""
    model_path = Path(model_path)
    lite_path = model_path.with_name("foodguard_model.tflite")
    if lite_path.is_file():
        model_path = lite_path
    class_names_path = Path(class_names_path)

    if not model_path.exists() and not class_names_path.exists():
        return (
            False,
            "Trained model and class mapping are not found in `models/`. "
            "Run `prepare_dataset.py` and `train_model.py` first.",
        )
    if not model_path.exists():
        return (
            False,
            f"Model file missing at `{model_path.name}`. Run `train_model.py` to generate it.",
        )
    if not class_names_path.exists():
        return (
            False,
            f"Class mapping file missing at `{class_names_path.name}`. Run `train_model.py` to generate it.",
        )
    return True, "Model is ready for real-time freshness analysis."


def load_class_names(class_names_path: Path = CLASS_NAMES_PATH) -> list[str]:
    """Load ordered list of class labels saved during model training."""
    with open(class_names_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict) and "classes" in data:
        return [str(x) for x in data["classes"]]
    if isinstance(data, dict):
        return [str(data[k]) for k in sorted(data.keys(), key=lambda x: int(x))]
    raise ValueError("Unsupported class_names.json format.")


def load_training_metrics(metrics_path: Path = METRICS_PATH) -> Optional[dict[str, Any]]:
    """Load real saved training/evaluation metrics if available."""
    path = Path(metrics_path)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def validate_and_open_image(file_obj: Any) -> Image.Image:
    """Safely open an uploaded image, fix EXIF orientation, and convert to RGB."""
    try:
        image = Image.open(file_obj)
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Unable to read this file as a valid image. Please upload a JPG, JPEG, or PNG photo."
        ) from exc

    image = ImageOps.exif_transpose(image)
    if image.width < 32 or image.height < 32:
        raise ValueError("Image resolution is too small (minimum 32x32 pixels).")
    return image.convert("RGB")


def preprocess_image_for_mobilenet(
    image: Image.Image,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """Resize and scale an RGB PIL image into MobileNetV2 input range [-1, 1].

    Doing the [-1, 1] scaling explicitly with NumPy avoids importing TensorFlow
    during lightweight unit tests and matches `mobilenet_v2.preprocess_input`.
    """
    rgb = image.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    arr = (arr / 127.5) - 1.0  # Exact equivalent of MobileNetV2 preprocess_input
    return np.expand_dims(arr, axis=0)


def check_image_visual_variance(image: Image.Image) -> bool:
    """Return False for nearly solid/blank images with almost no visual detail."""
    small = image.convert("RGB").resize((64, 64))
    arr = np.asarray(small, dtype=np.float32)
    return float(arr.std()) >= 6.0


def compute_normalized_entropy(probabilities: np.ndarray) -> float:
    """Compute Shannon entropy normalized to [0, 1]. Higher means more uncertain."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    probs = probs / probs.sum()
    n = len(probs)
    if n <= 1:
        return 0.0
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(entropy / math.log(n))


def interpret_prediction(
    probabilities: np.ndarray,
    class_names: list[str],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
) -> dict[str, Any]:
    """Turn a raw softmax probability vector into a structured, honest result."""
    probs = np.asarray(probabilities, dtype=np.float64).flatten()
    if len(probs) != len(class_names):
        raise ValueError(
            f"Probability length ({len(probs)}) does not match class count ({len(class_names)})."
        )

    # Guard in case model output needs normalization
    total = float(probs.sum())
    if total <= 0:
        raise ValueError("Model returned invalid zero probabilities.")
    probs = probs / total

    top_indices = np.argsort(probs)[::-1]
    best_idx = int(top_indices[0])
    best_prob = float(probs[best_idx])
    best_class = class_names[best_idx]
    food_name, freshness_label = parse_class_label(best_class)
    norm_entropy = compute_normalized_entropy(probs)

    top_predictions = []
    for idx in top_indices[: min(3, len(class_names))]:
        cls_name = class_names[int(idx)]
        fn, fr = parse_class_label(cls_name)
        top_predictions.append(
            {
                "class_label": cls_name,
                "food_category": fn,
                "freshness_label": fr,
                "probability": float(probs[int(idx)]),
            }
        )

    uncertain_reasons = []
    if best_prob < float(confidence_threshold):
        uncertain_reasons.append(
            f"confidence ({best_prob * 100:.1f}%) is below the {confidence_threshold * 100:.0f}% threshold"
        )
    if norm_entropy > float(entropy_threshold):
        uncertain_reasons.append(
            f"prediction spread is too wide (entropy {norm_entropy:.2f} > {entropy_threshold:.2f})"
        )

    is_uncertain = len(uncertain_reasons) > 0
    if is_uncertain:
        display_freshness = "Uncertain — Unsupported or Ambiguous Image"
        reason_text = (
            "The model could not make a confident freshness prediction because "
            + " and ".join(uncertain_reasons)
            + ". Please upload a clear, well-lit close-up of an apple, banana, or orange."
        )
    else:
        display_freshness = freshness_label
        reason_text = ""

    return {
        "predicted_class": best_class if not is_uncertain else None,
        "raw_top_class": best_class,
        "food_category": food_name if not is_uncertain else None,
        "raw_top_food": food_name,
        "freshness_status": display_freshness,
        "raw_top_freshness": freshness_label,
        "confidence": best_prob,
        "normalized_entropy": norm_entropy,
        "is_uncertain": is_uncertain,
        "uncertain_reason": reason_text,
        "top_predictions": top_predictions,
    }


def load_trained_model(
    model_path: Path = MODEL_PATH,
    class_names_path: Path = CLASS_NAMES_PATH,
) -> tuple[Any, list[str], tuple[int, int]]:
    """Load the trained Keras model, class labels, and expected input size."""
    ready, msg = is_model_ready(model_path, class_names_path)
    if not ready:
        raise FileNotFoundError(msg)

    lite_path = Path(model_path).with_name("foodguard_model.tflite")
    if lite_path.is_file():
        from ai_edge_litert.interpreter import Interpreter
        from threading import Lock

        interpreter = Interpreter(model_path=str(lite_path), num_threads=1)
        interpreter.allocate_tensors()
        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]
        class_names = load_class_names(class_names_path)
        if inp["dtype"] != np.float32 or out["dtype"] != np.float32:
            raise ValueError("Expected a float32 TensorFlow Lite model.")
        if int(out["shape"][-1]) != len(class_names):
            raise ValueError("Model output does not match class mapping.")

        class LiteModel:
            def __init__(self):
                self.lock = Lock()
                self.input_shape = tuple(inp["shape"])

            def predict(self, batch, verbose=0):
                with self.lock:
                    interpreter.set_tensor(inp["index"], np.asarray(batch, dtype=np.float32))
                    interpreter.invoke()
                    return interpreter.get_tensor(out["index"])

        return LiteModel(), class_names, (int(inp["shape"][2]), int(inp["shape"][1]))

    import tensorflow as tf  # Fallback when LiteRT model is absent

    model = tf.keras.models.load_model(str(model_path), compile=False)
    class_names = load_class_names(class_names_path)

    # Read input spatial size dynamically from the saved model
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    h = int(input_shape[1]) if input_shape[1] else DEFAULT_IMAGE_SIZE[0]
    w = int(input_shape[2]) if input_shape[2] else DEFAULT_IMAGE_SIZE[1]

    return model, class_names, (w, h)


def predict_food_image(
    image: Image.Image,
    model: Any,
    class_names: list[str],
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
) -> dict[str, Any]:
    """Run real MobileNetV2 inference on a PIL image and return structured output."""
    if not check_image_visual_variance(image):
        return {
            "predicted_class": None,
            "raw_top_class": None,
            "food_category": None,
            "raw_top_food": None,
            "freshness_status": "Uncertain — Blank or Low-Detail Image",
            "raw_top_freshness": "Unknown",
            "confidence": 0.0,
            "normalized_entropy": 1.0,
            "is_uncertain": True,
            "uncertain_reason": (
                "This image appears almost blank or solid-colored. Please capture or "
                "upload a clear photo of an apple, banana, or orange."
            ),
            "top_predictions": [],
        }

    batch = preprocess_image_for_mobilenet(image, target_size=image_size)
    probs = model.predict(batch, verbose=0)[0]
    return interpret_prediction(
        probs,
        class_names=class_names,
        confidence_threshold=confidence_threshold,
        entropy_threshold=entropy_threshold,
    )
