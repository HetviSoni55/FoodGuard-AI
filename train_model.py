"""MobileNetV2 transfer-learning training script for FoodGuard AI.

Designed for CPU-only, low-RAM laptops (such as 3.26 GB RAM / Intel i3):
  - Streams batches directly from disk via `tf.keras.utils.image_dataset_from_directory`
    so the entire dataset is never held in RAM.
  - Uses lightweight MobileNetV2 (alpha=0.75 or 1.0) at 160x160 default resolution.
  - Applies data augmentation ONLY on the training split.
  - Evaluates on the unseen held-out test split and exports REAL metrics,
    accuracy/loss plots, confusion matrix, and classification report.

Usage:
  python train_model.py
  python train_model.py --epochs 10 --batch-size 8 --img-size 160 --alpha 1.0
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless rendering for Windows CLI
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from utils.config import (
    CLASS_NAMES_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    HISTORY_PLOT_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
)


def plot_training_history(history_dict: dict[str, list[float]], output_path: Path) -> None:
    """Plot and save training vs validation accuracy and loss curves."""
    epochs = range(1, len(history_dict["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    axes[0].plot(epochs, history_dict["accuracy"], "o-", color="#059669", label="Train Accuracy")
    axes[0].plot(epochs, history_dict["val_accuracy"], "s--", color="#064E3B", label="Val Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history_dict["loss"], "o-", color="#D97706", label="Train Loss")
    axes[1].plot(epochs, history_dict["val_loss"], "s--", color="#DC2626", label="Val Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    """Plot and save a clear labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    display_names = [c.replace("_", " ").title() for c in class_names]
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(display_names, rotation=32, ha="right", fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(display_names, fontsize=9)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0F2922",
                fontweight="bold",
            )

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title("FoodGuard AI — Test Set Confusion Matrix")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train(
    data_dir: Path = PROCESSED_DATA_DIR,
    img_size: int = 160,
    batch_size: int = 8,
    epochs: int = 8,
    fine_tune_epochs: int = 0,
    alpha: float = 1.0,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> None:
    """Train MobileNetV2 on prepared train/val/test image directories."""
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"
    for d in (train_dir, val_dir, test_dir):
        if not d.exists():
            raise FileNotFoundError(
                f"Expected split directory not found: {d}\n"
                "Run `python prepare_dataset.py` first."
            )

    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.keras.utils.set_random_seed(seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    image_shape = (img_size, img_size)
    print(f"TensorFlow {tf.__version__} | Image size: {image_shape} | Batch size: {batch_size}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        str(train_dir),
        image_size=image_shape,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
        seed=seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        str(val_dir),
        image_size=image_shape,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        str(test_dir),
        image_size=image_shape,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = list(train_ds.class_names)
    num_classes = len(class_names)
    num_train = len(train_ds.file_paths)
    num_val = len(val_ds.file_paths)
    num_test = len(test_ds.file_paths)
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Counts -> train: {num_train}, val: {num_val}, test: {num_test}")

    # Save class mapping immediately
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)

    # Data augmentation applied ONLY to training data
    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.12),
        ],
        name="train_augmentation",
    )

    def prep_train(x, y):
        x = augmentation(x, training=True)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        return x, y

    def prep_eval(x, y):
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        return x, y

    # Keep prefetch small to stay safe on 3.26 GB RAM
    train_pipe = train_ds.map(prep_train, num_parallel_calls=1).prefetch(1)
    val_pipe = val_ds.map(prep_eval, num_parallel_calls=1).prefetch(1)
    test_pipe = test_ds.map(prep_eval, num_parallel_calls=1).prefetch(1)

    # Build MobileNetV2 transfer learning model (input expects [-1, 1] scaled RGB)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
        alpha=alpha,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(img_size, img_size, 3), name="rgb_input")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.35, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="freshness_output")(x)
    model = models.Model(inputs, outputs, name="FoodGuard_MobileNetV2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("\n--- Stage 1: Training classification head (base frozen) ---")
    hist1 = model.fit(
        train_pipe,
        validation_data=val_pipe,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    combined_history = {k: [float(v) for v in vals] for k, vals in hist1.history.items()}

    # Optional Stage 2: light fine-tuning of the top MobileNetV2 layers
    if fine_tune_epochs > 0:
        print("\n--- Stage 2: Fine-tuning top 20 MobileNetV2 layers ---")
        base_model.trainable = True
        for layer in base_model.layers[:-20]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist2 = model.fit(
            train_pipe,
            validation_data=val_pipe,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            verbose=1,
        )
        for k, vals in hist2.history.items():
            combined_history.setdefault(k, []).extend(float(v) for v in vals)

    # Load best checkpointed model for final unseen test evaluation
    best_model = tf.keras.models.load_model(str(MODEL_PATH))

    print("\n--- Evaluating best model on unseen TEST split ---")
    test_loss, test_acc = best_model.evaluate(test_pipe, verbose=1)

    y_true = []
    y_pred = []
    for batch_x, batch_y in test_pipe:
        preds = best_model.predict(batch_x, verbose=0)
        y_true.extend(np.argmax(batch_y.numpy(), axis=1).tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\nClassification Report (Test Set):\n")
    print(report_text)

    plot_training_history(combined_history, HISTORY_PLOT_PATH)
    plot_confusion_matrix(cm, class_names, CONFUSION_MATRIX_PATH)
    CLASSIFICATION_REPORT_PATH.write_text(report_text, encoding="utf-8")

    metrics_payload = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "architecture": f"MobileNetV2 (alpha={alpha})",
        "image_size": [img_size, img_size],
        "batch_size": batch_size,
        "epochs_head": epochs,
        "epochs_fine_tune": fine_tune_epochs,
        "classes": class_names,
        "num_train": num_train,
        "num_val": num_val,
        "num_test": num_test,
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "history": combined_history,
        "confusion_matrix": cm.tolist(),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    print(f"\nSaved model:                 {MODEL_PATH}")
    print(f"Saved class mapping:         {CLASS_NAMES_PATH}")
    print(f"Saved metrics JSON:          {METRICS_PATH}")
    print(f"Saved accuracy/loss plot:    {HISTORY_PLOT_PATH}")
    print(f"Saved confusion matrix plot: {CONFUSION_MATRIX_PATH}")
    print(f"Saved classification report: {CLASSIFICATION_REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FoodGuard AI MobileNetV2 classifier.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR, help="Processed train/val/test directory.")
    parser.add_argument("--img-size", type=int, default=160, help="Square input size (160 recommended for low-RAM CPU).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (8 recommended for 3.26 GB RAM).")
    parser.add_argument("--epochs", type=int, default=8, help="Number of frozen-base training epochs.")
    parser.add_argument("--fine-tune-epochs", type=int, default=0, help="Optional fine-tuning epochs.")
    parser.add_argument("--alpha", type=float, default=1.0, help="MobileNetV2 width multiplier (0.5, 0.75, or 1.0).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        alpha=args.alpha,
        learning_rate=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
