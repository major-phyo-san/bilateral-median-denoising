from __future__ import annotations

import cv2
import numpy as np

from ultrasound_app.processing.config import HIST_BINS


def extract_feature_vector(image: np.ndarray) -> np.ndarray:
    """
    Fixed-length vector: normalized histogram + global stats + mean gradient magnitude.
    """
    if image.ndim != 2:
        raise ValueError("Expected 2D grayscale")
    im = image.astype(np.float64, copy=False)
    hist, _ = np.histogram(im.ravel(), bins=HIST_BINS, range=(0.0, 256.0), density=True)
    mean = float(im.mean() / 255.0)
    std = float(im.std() / 255.0)
    gx = cv2.Sobel(im, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(im, cv2.CV_64F, 0, 1, ksize=3)
    grad_mean = float(np.sqrt(gx * gx + gy * gy).mean() / 255.0)
    return np.concatenate([hist, np.array([mean, std, grad_mean], dtype=np.float64)])


def extract_features_matrix(images: list[np.ndarray]) -> np.ndarray:
    if not images:
        return np.zeros((0, HIST_BINS + 3), dtype=np.float64)
    rows = [extract_feature_vector(im) for im in images]
    return np.stack(rows, axis=0)
