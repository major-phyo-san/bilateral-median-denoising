from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)


def list_images_in_dir(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            out.append(p)
    return out


def read_grayscale(path: Path) -> np.ndarray | None:
    """Load image as uint8 grayscale HxW, or None if unreadable."""
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        return None
    if arr.ndim == 2:
        return arr.astype(np.uint8, copy=False)
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        return arr[:, :, 0].astype(np.uint8, copy=False)
    return None
