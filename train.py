"""Train a CNN on MedMNIST PneumoniaMNIST and export everything the web app needs.

Run:
    python train.py                # sensible defaults
    python train.py --epochs 40 --batch-size 128

Outputs (created relative to this file):
    model/pneumonia_cnn.keras      trained Keras model
    model/metrics.json             test-set metrics + run metadata
    static/assets/confusion_matrix.png
    static/assets/training_history.png
    static/demo/demo_*.png         a balanced gallery of demo predictions
    static/demo/demo_meta.json     true/predicted labels for the gallery
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Use a non-interactive backend so plotting works on headless servers.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

from dataset import CLASS_NAMES, load_pneumoniamnist  # noqa: E402

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
ASSETS_DIR = ROOT / "static" / "assets"
DEMO_DIR = ROOT / "static" / "demo"
MODEL_PATH = MODEL_DIR / "pneumonia_cnn.keras"
METRICS_PATH = MODEL_DIR / "metrics.json"

IMG_SIZE = 64  # working resolution (MedMNIST PneumoniaMNIST 64x64 variant)
THRESHOLD = 0.5  # default; train.py tunes the real threshold on validation


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def preprocess(images: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] float32 and add a channel dimension -> (N, 28, 28, 1)."""
    x = images.astype("float32") / 255.0
    return x.reshape((-1, IMG_SIZE, IMG_SIZE, 1))


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(
    input_shape=(IMG_SIZE, IMG_SIZE, 1),
    output_bias: float | None = None,
    learning_rate: float = 3e-4,
) -> keras.Model:
    """A compact CNN for small grayscale chest X-rays (64x64) — binary class.

    ``output_bias`` should be log(pos/neg) of the training set. Seeding the
    final layer's bias with the class prior stops the network from getting
    stuck predicting a single class early in training (the failure mode that
    produced specificity=0 on the first run).
    """
    bias_init = (
        keras.initializers.Constant(float(output_bias))
        if output_bias is not None
        else "zeros"
    )
    # Mild augmentation improves generalization (fewer false positives) and is
    # automatically inactive at inference, so it ships inside the saved model.
    augment = keras.Sequential(
        [
            keras.layers.RandomRotation(0.06, fill_mode="constant"),
            keras.layers.RandomZoom(0.10, fill_mode="constant"),
            keras.layers.RandomTranslation(0.06, 0.06, fill_mode="constant"),
            keras.layers.RandomContrast(0.10),
        ],
        name="augment",
    )
    model = keras.Sequential(
        [
            keras.layers.Input(shape=input_shape),
            augment,
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.BatchNormalization(momentum=0.9),
            keras.layers.MaxPooling2D(),
            keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            keras.layers.BatchNormalization(momentum=0.9),
            keras.layers.MaxPooling2D(),
            keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            keras.layers.BatchNormalization(momentum=0.9),
            keras.layers.MaxPooling2D(),
            keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            keras.layers.BatchNormalization(momentum=0.9),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dropout(0.4),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(1, activation="sigmoid", bias_initializer=bias_init),
        ],
        name="pneumonia_cnn",
    )
    model.compile(
        # clipnorm tames occasional large updates; label_smoothing stops the
        # network from making over-confident predictions, which is what made the
        # validation loss spike to ~3.0 on the odd misclassified batch.
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


# --------------------------------------------------------------------------- #
# Plotting helpers
# --------------------------------------------------------------------------- #
ACCENT = "#2563eb"
VAL_COLOR = "#0f766e"   # teal — clearly distinct from the blue train line
INK = "#0f172a"
MUTED = "#94a3b8"
GRID = "#e8ecf1"

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "axes.titlesize": 12.5,
    "axes.titlepad": 10,
    "axes.labelcolor": "#475569",
    "axes.labelsize": 10.5,
    "xtick.color": "#64748b",
    "ytick.color": "#64748b",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.fontsize": 9.5,
})


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def plot_history(hist: dict, path: Path) -> None:
    epochs = list(range(1, len(hist["loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))

    # Best epoch = max val AUC (what EarlyStopping restores).
    best = int(np.argmax(hist["val_auc"])) + 1 if "val_auc" in hist else None
    acc_key = "accuracy" if "accuracy" in hist else "acc"

    panels = [
        (ax1, "loss", "val_loss", "Loss"),
        (ax2, acc_key, f"val_{acc_key}", "Accuracy"),
    ]
    for ax, tk, vk, title in panels:
        ax.plot(epochs, hist[tk], color=ACCENT, lw=1.8, label="train")
        ax.plot(epochs, hist[vk], color=VAL_COLOR, lw=1.5, alpha=0.9, label="validation")
        if best:
            ax.axvline(best, color=MUTED, ls=":", lw=1.1)
        ax.set_title(title, loc="left", color=INK, fontweight="600")
        ax.set_xlabel("epoch")
        ax.margins(x=0.02)
        _despine(ax)
        ax.legend(frameon=False, loc="best")
    if best:
        ax1.annotate(f"best (ep {best})", xy=(best, ax1.get_ylim()[1]),
                     xytext=(4, -4), textcoords="offset points",
                     fontsize=8.5, color=MUTED, va="top")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.3, 4))
    ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks([0, 1], labels=CLASS_NAMES)
    ax.set_yticks([0, 1], labels=CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix · test set", loc="left", color=INK, fontweight="600")

    # Light cell separators.
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    row_tot = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / row_tot[i, 0] * 100 if row_tot[i, 0] else 0
            ax.text(
                j, i, f"{cm[i, j]:,}\n{pct:.1f}%",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else INK,
                fontsize=13, linespacing=1.5,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray, auc: float, path: Path,
    threshold: float | None = None,
) -> None:
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.3, 4))
    ax.fill_between(fpr, tpr, color=ACCENT, alpha=0.08)
    ax.plot(fpr, tpr, color=ACCENT, lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="chance")

    # Mark the chosen operating point.
    if threshold is not None and len(thr):
        k = int(np.argmin(np.abs(thr - threshold)))
        ax.scatter([fpr[k]], [tpr[k]], color=INK, zorder=5, s=36)
        ax.annotate(
            f"operating point\n(thr {threshold:.2f})",
            xy=(fpr[k], tpr[k]), xytext=(14, -6), textcoords="offset points",
            fontsize=8.5, color=INK, va="top",
        )

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve · test set", loc="left", color=INK, fontweight="600")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, loc="lower right")
    _despine(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def export_demo_gallery(
    x_test_raw: np.ndarray,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    per_class: int = 4,
) -> None:
    """Save a balanced set of test images with their predictions for the UI."""
    from PIL import Image

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    # Clear stale demo files from previous runs.
    for old in DEMO_DIR.glob("demo_*.png"):
        old.unlink()

    meta = []
    rng = np.random.default_rng(42)
    for cls in (0, 1):
        idx = np.where(y_test == cls)[0]
        chosen = rng.choice(idx, size=min(per_class, len(idx)), replace=False)
        for n, i in enumerate(chosen):
            fname = f"demo_{cls}_{n}.png"
            # Save at the model's native resolution so the file round-trips through
            # app.py's preprocessing identically — the gallery label below then
            # matches what a live upload of the same file produces. The UI
            # upscales it crisply with image-rendering: pixelated.
            img = Image.fromarray(x_test_raw[i].astype("uint8"), mode="L")
            img.save(DEMO_DIR / fname)
            prob = float(y_prob[i])
            pred = int(prob >= threshold)
            meta.append(
                {
                    "file": fname,
                    "true": CLASS_NAMES[int(y_test[i])],
                    "pred": CLASS_NAMES[pred],
                    "correct": pred == int(y_test[i]),
                    "confidence": round(prob if pred == 1 else 1.0 - prob, 4),
                }
            )

    with open(DEMO_DIR / "demo_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)


def choose_threshold(y_true, y_prob, target_sensitivity: float = 0.95) -> float:
    """Pick a screening-oriented decision threshold on the validation set.

    We want to rarely miss pneumonia, so we keep sensitivity >= target and,
    among the thresholds that satisfy it, take the one giving the highest
    specificity (fewest false alarms). This is far more stable than a raw
    balanced-accuracy argmax, which on a small validation set can collapse to
    the edge of the search range. Falls back to balanced accuracy if the
    sensitivity target is unreachable.
    """
    cands = np.round(np.arange(0.02, 0.961, 0.01), 4)
    best_t, best_spec = None, -1.0
    for t in cands:
        tn, fp, fn, tp = confusion_matrix(
            y_true, (y_prob >= t).astype(int), labels=[0, 1]
        ).ravel()
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        if sens >= target_sensitivity and spec > best_spec:
            best_spec, best_t = spec, float(t)
    if best_t is not None:
        return best_t
    # Fallback: maximise balanced accuracy.
    best_t, best_bal = 0.5, -1.0
    for t in cands:
        bal = balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if bal > best_bal:
            best_bal, best_t = bal, float(t)
    return best_t


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PneumoniaMNIST CNN")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    keras.utils.set_random_seed(args.seed)

    for d in (MODEL_DIR, ASSETS_DIR, DEMO_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading PneumoniaMNIST ...")
    data = load_pneumoniamnist(size=IMG_SIZE)
    (x_train_raw, y_train), (x_val_raw, y_val), (x_test_raw, y_test) = (
        data["train"],
        data["val"],
        data["test"],
    )
    print(
        f"  train={len(y_train)}  val={len(y_val)}  test={len(y_test)} "
        f"(pneumonia rate train={(y_train == 1).mean():.2f})"
    )

    x_train = preprocess(x_train_raw)
    x_val = preprocess(x_val_raw)
    x_test = preprocess(x_test_raw)

    # Balance the loss against class imbalance.
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"  class weights: {class_weight}")

    # Seed the output bias with the class prior log(pos/neg).
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    initial_bias = float(np.log(pos / neg))
    print(f"  output bias init: {initial_bias:.4f}")

    model = build_model(output_bias=initial_bias)
    model.summary()

    # Monitor val AUC (mode='max'): on the first run, watching val_loss froze a
    # degenerate all-pneumonia model. AUC reflects ranking quality and is robust
    # to the class imbalance.
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc", mode="max", factor=0.5, patience=4, min_lr=1e-6
        ),
    ]

    print("Training ...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    # ------------------------------------------------------------------ #
    # Tune the decision threshold on VALIDATION (never the test set).
    # We pick the threshold maximising balanced accuracy = (sensitivity +
    # specificity) / 2, which directly trades off false positives against
    # false negatives instead of blindly using 0.5.
    # ------------------------------------------------------------------ #
    val_prob = model.predict(x_val, verbose=0).reshape(-1)
    threshold = choose_threshold(y_val, val_prob, target_sensitivity=0.95)
    val_bal = balanced_accuracy_score(y_val, (val_prob >= threshold).astype(int))
    print(f"  tuned threshold: {threshold:.3f} (val balanced acc {val_bal:.4f})")

    # ------------------------------------------------------------------ #
    # Evaluate on the held-out test set
    # ------------------------------------------------------------------ #
    print("Evaluating on test set ...")
    y_prob = model.predict(x_test, verbose=0).reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    metrics = {
        "model": "pneumonia_cnn",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "epochs_run": len(history.history["loss"]),
        "threshold": round(threshold, 4),
        "test": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "specificity": round(float(specificity), 4),
            "auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        },
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "counts": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "class_names": CLASS_NAMES,
    }

    print(json.dumps(metrics["test"], indent=2))

    # ------------------------------------------------------------------ #
    # Persist artifacts
    # ------------------------------------------------------------------ #
    model.save(MODEL_PATH)
    with open(METRICS_PATH, "w") as fh:
        json.dump(metrics, fh, indent=2)
    # Persist the training history so plots can be regenerated without retraining.
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(MODEL_DIR / "history.json", "w") as fh:
        json.dump(hist, fh)

    plot_history(hist, ASSETS_DIR / "training_history.png")
    plot_confusion_matrix(cm, ASSETS_DIR / "confusion_matrix.png")
    plot_roc_curve(y_test, y_prob, metrics["test"]["auc"],
                   ASSETS_DIR / "roc_curve.png", threshold=threshold)
    export_demo_gallery(x_test_raw, y_test, y_prob, threshold=threshold)

    print(f"\nSaved model    -> {MODEL_PATH}")
    print(f"Saved metrics  -> {METRICS_PATH}")
    print(f"Saved plots    -> {ASSETS_DIR}")
    print(f"Saved demo set -> {DEMO_DIR}")
    print("\nDone. Start the web app with:  python app.py")


if __name__ == "__main__":
    main()
