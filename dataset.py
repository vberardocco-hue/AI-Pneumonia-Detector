"""Loader for the MedMNIST PneumoniaMNIST dataset.

PneumoniaMNIST is a binary classification dataset of grayscale chest
X-ray images:

    label 0 -> normal
    label 1 -> pneumonia

This module returns the three official splits (train / val / test) as plain
NumPy arrays so the rest of the project never has to depend on torch.

Two loading strategies are attempted, in order:

  1. The official ``medmnist`` Python package (the documented path).
  2. A direct download of ``pneumoniamnist.npz`` from Zenodo, cached locally.

Either way the data is cached under ``~/.medmnist`` (or ``$MEDMNIST_HOME``)
so subsequent runs are offline.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# Human-readable class names, indexed by integer label.
CLASS_NAMES = ["Normal", "Pneumonia"]

# Working resolution. MedMNIST provides PneumoniaMNIST at 28, 64, 128 and 224.
# 64 keeps training fast on CPU while giving the model far more detail than 28.
DEFAULT_SIZE = 64


def _npz_name(size: int) -> str:
    return "pneumoniamnist.npz" if size == 28 else f"pneumoniamnist_{size}.npz"


def _npz_urls(size: int) -> list[str]:
    """Candidate mirrors for the raw npz file (used only as a fallback)."""
    name = _npz_name(size)
    return [f"https://zenodo.org/records/10519652/files/{name}?download=1"]


Split = Tuple[np.ndarray, np.ndarray]


def _cache_dir() -> Path:
    root = os.environ.get("MEDMNIST_HOME", str(Path.home() / ".medmnist"))
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_via_medmnist(size: int) -> Dict[str, Split]:
    """Load using the official medmnist package."""
    from medmnist import PneumoniaMNIST  # local import: optional dependency

    splits: Dict[str, Split] = {}
    for split in ("train", "val", "test"):
        ds = PneumoniaMNIST(split=split, download=True, size=size)
        imgs = np.asarray(ds.imgs)                    # (N, size, size), uint8
        labels = np.asarray(ds.labels).reshape(-1)    # (N,)
        splits[split] = (imgs, labels.astype("int64"))
    return splits


def _download_npz(size: int) -> Path:
    target = _cache_dir() / _npz_name(size)
    if target.exists():
        return target

    last_error: Exception | None = None
    for url in _npz_urls(size):
        try:
            print(f"Downloading PneumoniaMNIST from {url} ...")
            tmp = target.with_suffix(".tmp")
            urllib.request.urlretrieve(url, tmp)  # noqa: S310 (trusted host)
            tmp.replace(target)
            print(f"Saved to {target}")
            return target
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
            print(f"  failed: {exc}")
    raise RuntimeError(
        f"Could not download {_npz_name(size)} from any known mirror. "
        "Install the 'medmnist' package or place the npz in "
        f"{_cache_dir()} manually."
    ) from last_error


def _load_via_download(size: int) -> Dict[str, Split]:
    """Load by reading the raw npz file directly."""
    path = _download_npz(size)
    with np.load(path) as data:
        return {
            "train": (data["train_images"], data["train_labels"].reshape(-1).astype("int64")),
            "val": (data["val_images"], data["val_labels"].reshape(-1).astype("int64")),
            "test": (data["test_images"], data["test_labels"].reshape(-1).astype("int64")),
        }


def load_pneumoniamnist(size: int = DEFAULT_SIZE) -> Dict[str, Split]:
    """Return {'train', 'val', 'test'} -> (images, labels).

    Images are uint8 arrays of shape (N, size, size); labels are int64 (N,).
    """
    try:
        return _load_via_medmnist(size)
    except Exception as exc:  # noqa: BLE001 - intentional broad fallback
        print(f"medmnist package unavailable ({exc}); falling back to direct download.")
        return _load_via_download(size)


def file_md5(path: str | Path) -> str:
    """Small helper used by tooling/tests to fingerprint the cached npz."""
    h = hashlib.md5()  # noqa: S324 - integrity check only, not security
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    data = load_pneumoniamnist()
    for split, (x, y) in data.items():
        pos = int((y == 1).sum())
        print(
            f"{split:>5}: images={x.shape} labels={y.shape} "
            f"normal={len(y) - pos} pneumonia={pos}"
        )
