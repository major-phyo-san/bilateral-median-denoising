from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity as ssim_fn


def mse_uint8(reference: np.ndarray, compared: np.ndarray) -> float:
    """Mean squared error in raw 0–255 space."""
    a = reference.astype(np.float64)
    b = compared.astype(np.float64)
    return float(np.mean((a - b) ** 2))


def psnr_uint8(reference: np.ndarray, compared: np.ndarray) -> float:
    m = mse_uint8(reference, compared)
    if m <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0**2) / m))


def ssim_uint8(reference: np.ndarray, compared: np.ndarray) -> float:
    """SSIM for single-channel uint8; channel_axis for scikit-image >= 0.19."""
    try:
        return float(ssim_fn(reference, compared, data_range=255, channel_axis=None))
    except TypeError:
        return float(ssim_fn(reference, compared, data_range=255))


def aggregate_image_metrics(
    references: list[np.ndarray],
    denoised: list[np.ndarray],
) -> tuple[float, float, float]:
    """Mean PSNR (dB), mean SSIM, mean MSE across pairs."""
    if len(references) != len(denoised) or not references:
        return float("nan"), float("nan"), float("nan")
    psnrs: list[float] = []
    ssims: list[float] = []
    mses: list[float] = []
    for ref, den in zip(references, denoised, strict=True):
        mses.append(mse_uint8(ref, den))
        psnrs.append(psnr_uint8(ref, den))
        ssims.append(ssim_uint8(ref, den))
    return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(mses))
