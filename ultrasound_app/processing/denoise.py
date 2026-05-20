from __future__ import annotations

import cv2
import numpy as np

from ultrasound_app.processing.config import (
    BILATERAL_D,
    BILATERAL_SIGMA_COLOR,
    BILATERAL_SIGMA_SPACE,
    MEDIAN_KSIZE,
)


def bilateral_filter(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return cv2.bilateralFilter(
        image,
        d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )


def median_filter(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    k = MEDIAN_KSIZE
    if k % 2 == 0:
        k += 1
    return cv2.medianBlur(image, k)


def bilateral_batch(images: list[np.ndarray]) -> list[np.ndarray]:
    return [bilateral_filter(im) for im in images]


def median_batch(images: list[np.ndarray]) -> list[np.ndarray]:
    return [median_filter(im) for im in images]
