"""Stub pipeline controller: logs actions until real implementations are wired."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class BranchVerificationView:
    """Per-filter outcome for the single-image verify tab (values are pre-formatted for the UI)."""

    psnr: str
    ssim: str
    mse: str
    prediction: str


@dataclass(frozen=True)
class SingleImageVerificationResult:
    bilateral: BranchVerificationView
    median: BranchVerificationView


class PipelineController:
    """Coordinates pipeline steps; GUI depends on this facade (Single Responsibility)."""

    def __init__(self, log: Callable[[str], None]) -> None:
        self._log = log
        self._dataset_root: Path | None = None
        self._models_trained = False

    def set_dataset_root(self, root: Path) -> None:
        self._dataset_root = root
        self._models_trained = False
        self._log(f"Dataset root set: {root}")

    def has_dataset(self) -> bool:
        return self._dataset_root is not None and self._dataset_root.is_dir()

    def can_verify_single_image(self) -> bool:
        return self._models_trained

    def run_full_analysis(self) -> None:
        """End-to-end: preprocess → bilateral (store metrics) → median (store metrics) → features → KNN → metrics → predict → compare."""
        self._require_dataset()
        self._log("======== Full analysis started ========")
        self._preprocess()
        self._denoise_bilateral_then_median()
        self._extract_features()
        self._train_classify_knn()
        self._compute_metrics()
        self._predict_test()
        self._compare_filters()
        self._models_trained = True
        self._log("======== Full analysis finished ========")

    def verify_single_image(self, image_path: Path) -> SingleImageVerificationResult:
        """Denoise with both filters, compute quality metrics vs original, KNN predict per branch."""
        if not image_path.is_file():
            raise RuntimeError("Image file not found.")
        self._require_trained_models()
        self._log(f"Single-image verify: {image_path}")
        # Scaffold: replace with bilateral/median pipelines + real PSNR/SSIM/MSE + KNN predict.
        stub = BranchVerificationView(
            psnr="—",
            ssim="—",
            mse="—",
            prediction="(implement KNN + metrics)",
        )
        return SingleImageVerificationResult(bilateral=stub, median=stub)

    def _preprocess(self) -> None:
        self._log("Preprocess: not implemented (scaffold).")

    def _denoise_bilateral_then_median(self) -> None:
        self._log("Denoising 1/2 — bilateral filter…")
        self._log("Bilateral denoising + metrics snapshot: not implemented (scaffold).")
        self._log("Denoising 2/2 — median filter…")
        self._log("Median denoising + metrics snapshot: not implemented (scaffold).")

    def _extract_features(self) -> None:
        self._log("Feature extraction: not implemented (scaffold).")

    def _train_classify_knn(self) -> None:
        self._log("KNN train/evaluate: not implemented (scaffold).")

    def _compute_metrics(self) -> None:
        self._log("PSNR / SSIM / MSE / accuracy: not implemented (scaffold).")

    def _predict_test(self) -> None:
        self._log("Predict test set (± pregnancy): not implemented (scaffold).")

    def _compare_filters(self) -> None:
        self._log("Compare bilateral vs median: not implemented (scaffold).")

    def _require_dataset(self) -> None:
        if not self.has_dataset():
            raise RuntimeError(
                "Select a dataset folder first: negative-preg/ and positive-preg/, "
                "each with train/, test/, and validation/."
            )

    def _require_trained_models(self) -> None:
        if not self._models_trained:
            raise RuntimeError(
                "Train the pipelines first: open Batch analysis → load dataset → Run full analysis."
            )
