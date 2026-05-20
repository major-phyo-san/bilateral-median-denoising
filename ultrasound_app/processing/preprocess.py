from __future__ import annotations

import cv2
import numpy as np

from ultrasound_app.processing.config import TARGET_SIZE


def preprocess_grayscale(image: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    """
    Resize to target_size (width, height), single channel uint8.
    """
    if image.ndim != 2:
        raise ValueError("Expected 2D grayscale image")
    w, h = target_size
    if image.shape[1] == w and image.shape[0] == h:
        return image.astype(np.uint8, copy=False)
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def preprocess_batch(images: list[np.ndarray], target_size: tuple[int, int] = TARGET_SIZE) -> list[np.ndarray]:
    return [preprocess_grayscale(im, target_size) for im in images]
