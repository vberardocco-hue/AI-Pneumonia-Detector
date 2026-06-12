"""Command-line inference for the trained PneumoniaMNIST CNN.

Usage:
    python predict.py path/to/xray.png
    python predict.py img1.png img2.jpg ...

For each image prints one JSON line with label, probability, and confidence:

    {"file": "img1.png", "label": "Pneumonia", "p_pneumonia": 0.94,
     "confidence": 0.94, "threshold": 0.08}

This script is the small, deployable inference layer. The Flask web demo lives
in a separate (non-public) repository so the model and training pipeline can be
shared openly without giving away the polished product.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "pneumonia_cnn.keras"
METRICS_PATH = ROOT / "model" / "metrics.json"

IMG_SIZE = 64
DEFAULT_THRESHOLD = 0.5
CLASS_NAMES = ["Normal", "Pneumonia"]


def get_threshold() -> float:
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        if "threshold" in m:
            return float(m["threshold"])
    return DEFAULT_THRESHOLD


def preprocess(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    if img.size != (IMG_SIZE, IMG_SIZE):
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return (np.asarray(img, dtype="float32") / 255.0).reshape((1, IMG_SIZE, IMG_SIZE, 1))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classify chest X-rays as Normal or Pneumonia."
    )
    parser.add_argument("images", nargs="+", help="Paths to images (PNG / JPG / etc.)")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print(
            f"ERROR: model not found at {MODEL_PATH}. "
            "Run `python train.py` first, or download the trained model.",
            file=sys.stderr,
        )
        return 2

    # Heavy import deferred so --help is instant.
    from tensorflow import keras

    model = keras.models.load_model(MODEL_PATH)
    threshold = get_threshold()

    rc = 0
    for raw in args.images:
        p = Path(raw)
        if not p.exists():
            print(json.dumps({"file": raw, "error": "file not found"}))
            rc = 1
            continue
        try:
            x = preprocess(p)
        except (UnidentifiedImageError, OSError):
            print(json.dumps({"file": str(p), "error": "not a readable image"}))
            rc = 1
            continue
        prob = float(model.predict(x, verbose=0)[0][0])
        pred = int(prob >= threshold)
        conf = prob if pred == 1 else 1.0 - prob
        print(json.dumps({
            "file": str(p),
            "label": CLASS_NAMES[pred],
            "p_pneumonia": round(prob, 4),
            "confidence": round(conf, 4),
            "threshold": round(threshold, 4),
        }))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
