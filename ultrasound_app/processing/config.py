"""Shared numeric parameters for preprocessing and denoising."""

from __future__ import annotations

# Grayscale resize (width, height) for all pipeline stages
TARGET_SIZE: tuple[int, int] = (256, 256)

# KNN
KNN_N_NEIGHBORS: int = 5

# Bilateral filter (OpenCV): diameter, sigmaColor, sigmaSpace
BILATERAL_D: int = 9
BILATERAL_SIGMA_COLOR: float = 75.0
BILATERAL_SIGMA_SPACE: float = 75.0

# Median blur kernel size (odd, >=3)
MEDIAN_KSIZE: int = 5

# Histogram feature bins
HIST_BINS: int = 32
