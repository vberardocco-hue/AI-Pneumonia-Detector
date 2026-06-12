# AI Pneumonia Detector

A compact Convolutional Neural Network that classifies chest X-ray images as
**Normal** or **Pneumonia**. Trained on
[MedMNIST](https://medmnist.com/) PneumoniaMNIST (64×64 grayscale) with
TensorFlow / Keras.

> ⚠️ **Research and educational demo only.** This is **not a medical device**
> and must not be used for clinical diagnosis. The model operates on
> downsampled 64×64 grayscale images.

This repository contains the **training pipeline, the trained model, the
evaluation, and a command-line inference tool**. The polished web UI lives in a
separate private repository.

---

## Results on the held-out test set

| Metric | Value |
|---|---:|
| Accuracy | **92.5 %** |
| Precision | 91.7 % |
| Recall (sensitivity) | 96.7 % |
| Specificity | 85.5 % |
| F1 score | 94.1 % |
| ROC AUC | **0.973** |

**Confusion matrix (test set, 624 images):**

|              | Predicted Normal | Predicted Pneumonia |
|---|---:|---:|
| **Actual Normal**    | 200 (85.5 %) | 34 (14.5 %) |
| **Actual Pneumonia** |  13 (3.3 %) | 377 (96.7 %) |

Only **13 missed pneumonia cases** out of 390 — the metric that matters most
for a screening tool. Decision threshold is **tuned on the validation set**
(highest specificity while keeping sensitivity ≥ 0.95), not fixed at 0.5.

<table>
  <tr>
    <td><img src="docs/confusion_matrix.png" alt="Confusion matrix" width="380"/></td>
    <td><img src="docs/roc_curve.png" alt="ROC curve" width="380"/></td>
  </tr>
</table>

<p><img src="docs/training_history.png" alt="Training history" width="760"/></p>

---

## What the network learns

The pipeline addresses three common failure modes head-on:

1. **Class imbalance.** PneumoniaMNIST is 75 % pneumonia. Training uses
   balanced class weights *and* seeds the output bias with `log(pos/neg)` so
   the network does not collapse to predicting a single class.
2. **Unstable training.** Label smoothing (0.05) + gradient clipping +
   `BatchNormalization(momentum=0.9)` keep the validation loss from spiking on
   over-confident misclassifications.
3. **The wrong operating point.** A 0.5 threshold is rarely optimal on
   imbalanced data. The threshold is chosen on the *validation* set to favour
   sensitivity (catching pneumonia) while keeping false alarms low, then
   evaluated honestly on the held-out test set.

The model is a small CNN (≈ 258 k parameters): four convolutional blocks with
batch normalisation, light data augmentation (rotation, zoom, translation,
contrast), global average pooling, and a sigmoid head.

---

## Project layout

```
ai-pneumonia-detector/
├── dataset.py              # PneumoniaMNIST loader (medmnist + direct-download fallback)
├── train.py                # Build the CNN, train, evaluate, export artifacts
├── predict.py              # CLI inference on one or more images
├── requirements.txt
├── model/
│   ├── pneumonia_cnn.keras # trained model (≈ 3 MB, included)
│   ├── metrics.json        # test-set metrics + tuned threshold
│   └── history.json        # per-epoch training history
├── static/assets/          # plots used by the metrics panel (same as docs/)
└── docs/                   # README assets
```

---

## Quick start

```bash
# 1. (Recommended) virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Classify your own X-ray (no training required — model is included)
python predict.py path/to/chest_xray.png
# → {"file": ".../chest_xray.png", "label": "Pneumonia",
#    "p_pneumonia": 0.94, "confidence": 0.94, "threshold": 0.08}

# 3b. Or re-train from scratch (downloads the dataset on first run)
python train.py
#    options: python train.py --epochs 70 --batch-size 64
```

The first `train.py` (or first `predict.py` call that needs the dataset)
downloads PneumoniaMNIST under `~/.medmnist` and caches it there. Subsequent
runs are offline.

---

## A note on what's NOT here

A small Flask-based web UI exists in a private repository:

- drag-and-drop upload, live preview, confidence meter
- minimal blue/white interface
- demo gallery with sample predictions

The split is deliberate: this public repo focuses on the *science* — the
training pipeline, the evaluation, the trained weights — so the work is fully
reproducible and inspectable, while the polished product stays private. If you
want a demo, open an issue.

---

## Limitations

- **Low input resolution.** 64×64 caps achievable accuracy; this matches the
  MedMNIST benchmark and is fine for a teaching project, but real radiology
  systems run on 224×224 or 512×512 and use much larger backbones.
- **Single-source dataset.** The model has only seen PneumoniaMNIST. Without
  domain-adaptation it will not generalise to arbitrary X-ray equipment,
  paediatric vs adult populations, or other diseases that mimic pneumonia.
- **Two-class problem.** There is no "uncertain" or "out-of-distribution"
  output; non-X-ray images still receive a Normal/Pneumonia label.

---

## License

[MIT](LICENSE).
