"""Orchestrates dataset load, denoising, features, KNN, and metrics for batch + single-image verify."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ultrasound_app.core.dataset_layout import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VALIDATION
from ultrasound_app.processing import denoise, features, metrics as imetrics
from ultrasound_app.processing.config import KNN_N_NEIGHBORS, TARGET_SIZE
from ultrasound_app.processing.dataset import load_all_splits
from ultrasound_app.processing.image_io import read_grayscale
from ultrasound_app.processing.preprocess import preprocess_batch, preprocess_grayscale


@dataclass(frozen=True)
class BranchVerificationView:
    psnr: str
    ssim: str
    mse: str
    prediction: str


@dataclass(frozen=True)
class SingleImageVerificationResult:
    bilateral: BranchVerificationView
    median: BranchVerificationView


def _fmt_float(x: float, nd: int = 4) -> str:
    if x != x:  # NaN
        return "—"
    if np.isinf(x):
        return "∞"
    return f"{x:.{nd}f}"


def _prediction_label(class_index: int) -> str:
    if class_index == 1:
        return "Positive (pregnant)"
    if class_index == 0:
        return "Negative (non-pregnant)"
    return f"Unknown class ({class_index})"


class PipelineController:
    def __init__(self, log: Callable[[str], None]) -> None:
        self._log = log
        self._dataset_root: Path | None = None
        self._models_trained = False
        self._knn_bi: Pipeline | None = None
        self._knn_me: Pipeline | None = None
        self._display_metrics: dict[str, dict[str, str]] | None = None
        self._comparison_summary: str | None = None

    def set_dataset_root(self, root: Path) -> None:
        self._dataset_root = root
        self._models_trained = False
        self._knn_bi = None
        self._knn_me = None
        self._display_metrics = None
        self._comparison_summary = None
        self._log(f"Dataset root set: {root}")

    def has_dataset(self) -> bool:
        return self._dataset_root is not None and self._dataset_root.is_dir()

    def can_verify_single_image(self) -> bool:
        return self._models_trained

    def get_display_metrics(self) -> dict[str, dict[str, str]] | None:
        return self._display_metrics

    def get_comparison_summary(self) -> str | None:
        return self._comparison_summary

    def run_full_analysis(self, progress: Callable[[int], None] | None = None) -> None:
        self._require_dataset()
        root = self._dataset_root
        assert root is not None

        self._log("======== Full analysis started ========")
        if progress:
            progress(0)

        self._log("Loading images (train / validation / test)…")
        splits = load_all_splits(root, self._log)
        for name, data in splits.items():
            self._log(f"  {name}: {len(data.images)} images")

        train = splits[SPLIT_TRAIN]
        val = splits[SPLIT_VALIDATION]
        test = splits[SPLIT_TEST]

        if len(train.images) == 0:
            raise RuntimeError("No training images found. Check class folders under train/.")
        if len(set(train.labels.tolist())) < 2:
            raise RuntimeError("Training set needs both classes (negative and positive).")
        if len(test.images) == 0:
            raise RuntimeError("No test images found. Check class folders under test/.")

        if progress:
            progress(10)
        self._log("Preprocessing (grayscale resize)…")
        clean_train = preprocess_batch(train.images)
        clean_val = preprocess_batch(val.images)
        clean_test = preprocess_batch(test.images)
        if progress:
            progress(25)

        self._log("Denoising 1/2 — bilateral filter…")
        den_bi_train = denoise.bilateral_batch(clean_train)
        den_bi_val = denoise.bilateral_batch(clean_val)
        den_bi_test = denoise.bilateral_batch(clean_test)
        if progress:
            progress(45)

        self._log("Denoising 2/2 — median filter…")
        den_me_train = denoise.median_batch(clean_train)
        den_me_val = denoise.median_batch(clean_val)
        den_me_test = denoise.median_batch(clean_test)
        if progress:
            progress(60)

        self._log("Feature extraction (per filter branch)…")
        X_bi_tr = features.extract_features_matrix(den_bi_train)
        X_bi_te = features.extract_features_matrix(den_bi_test)
        X_me_tr = features.extract_features_matrix(den_me_train)
        X_me_te = features.extract_features_matrix(den_me_test)
        if progress:
            progress(75)
        y_tr = train.labels
        y_te = test.labels

        n_neighbors = max(1, min(KNN_N_NEIGHBORS, len(X_bi_tr)))

        self._log(f"KNN training (k={n_neighbors}, scaler + Euclidean)…")
        self._knn_bi = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, weights="uniform")),
            ]
        )
        self._knn_me = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, weights="uniform")),
            ]
        )
        self._knn_bi.fit(X_bi_tr, y_tr)
        self._knn_me.fit(X_me_tr, y_tr)
        if progress:
            progress(90)

        acc_bi = float(self._knn_bi.score(X_bi_te, y_te))
        acc_me = float(self._knn_me.score(X_me_te, y_te))
        self._log(f"  Test accuracy — bilateral: {_fmt_float(acc_bi)}, median: {_fmt_float(acc_me)}")

        self._log("Image quality vs preprocessed original (mean over test set)…")
        psnr_bi, ssim_bi, mse_bi = imetrics.aggregate_image_metrics(clean_test, den_bi_test)
        psnr_me, ssim_me, mse_me = imetrics.aggregate_image_metrics(clean_test, den_me_test)

        self._log("Test-set predictions (confusion-style check: per-class accuracy in log)…")
        pred_bi = self._knn_bi.predict(X_bi_te)
        pred_me = self._knn_me.predict(X_me_te)
        self._log(f"  Bilateral misclassified: {int(np.sum(pred_bi != y_te))} / {len(y_te)}")
        self._log(f"  Median misclassified: {int(np.sum(pred_me != y_te))} / {len(y_te)}")

        self._display_metrics = {
            "bilateral": {
                "psnr": _fmt_float(psnr_bi),
                "ssim": _fmt_float(ssim_bi),
                "mse": _fmt_float(mse_bi),
                "accuracy": _fmt_float(acc_bi),
            },
            "median": {
                "psnr": _fmt_float(psnr_me),
                "ssim": _fmt_float(ssim_me),
                "mse": _fmt_float(mse_me),
                "accuracy": _fmt_float(acc_me),
            },
        }

        self._comparison_summary = self._pick_better_filter(
            acc_bi, acc_me, ssim_bi, ssim_me, psnr_bi, psnr_me, mse_bi, mse_me
        )
        self._log(self._comparison_summary)

        if len(val.images) > 0:
            self._log(
                f"Note: {len(val.images)} validation images loaded — reserved for future tuning "
                "(current KNN uses train→test only)."
            )

        self._models_trained = True
        if progress:
            progress(100)
        self._log("======== Full analysis finished ========")

    def verify_single_image(self, image_path: Path) -> SingleImageVerificationResult:
        if not image_path.is_file():
            raise RuntimeError("Image file not found.")
        self._require_trained_models()
        if self._knn_bi is None or self._knn_me is None:
            raise RuntimeError("Internal error: models missing after training.")

        raw = read_grayscale(image_path)
        if raw is None:
            raise RuntimeError("Could not read image (unsupported or corrupt file).")

        clean = preprocess_grayscale(raw, TARGET_SIZE)
        den_bi = denoise.bilateral_filter(clean)
        den_me = denoise.median_filter(clean)

        psnr_bi = imetrics.psnr_uint8(clean, den_bi)
        psnr_me = imetrics.psnr_uint8(clean, den_me)
        ssim_bi = imetrics.ssim_uint8(clean, den_bi)
        ssim_me = imetrics.ssim_uint8(clean, den_me)
        mse_bi = imetrics.mse_uint8(clean, den_bi)
        mse_me = imetrics.mse_uint8(clean, den_me)

        v_bi = features.extract_feature_vector(den_bi).reshape(1, -1)
        v_me = features.extract_feature_vector(den_me).reshape(1, -1)
        cls_bi = int(self._knn_bi.predict(v_bi)[0])
        cls_me = int(self._knn_me.predict(v_me)[0])

        return SingleImageVerificationResult(
            bilateral=BranchVerificationView(
                psnr=_fmt_float(psnr_bi),
                ssim=_fmt_float(ssim_bi),
                mse=_fmt_float(mse_bi),
                prediction=_prediction_label(cls_bi),
            ),
            median=BranchVerificationView(
                psnr=_fmt_float(psnr_me),
                ssim=_fmt_float(ssim_me),
                mse=_fmt_float(mse_me),
                prediction=_prediction_label(cls_me),
            ),
        )

    @staticmethod
    def _pick_better_filter(
        acc_bi: float,
        acc_me: float,
        ssim_bi: float,
        ssim_me: float,
        psnr_bi: float,
        psnr_me: float,
        mse_bi: float,
        mse_me: float,
    ) -> str:
        parts: list[str] = ["Filter comparison (test set):"]

        if acc_bi > acc_me:
            parts.append(f"  Classification accuracy: bilateral leads ({_fmt_float(acc_bi)} vs {_fmt_float(acc_me)}).")
        elif acc_me > acc_bi:
            parts.append(f"  Classification accuracy: median leads ({_fmt_float(acc_me)} vs {_fmt_float(acc_bi)}).")
        else:
            parts.append(f"  Classification accuracy: tie ({_fmt_float(acc_bi)}).")

        if ssim_bi > ssim_me:
            parts.append(f"  Mean SSIM vs original: bilateral leads ({_fmt_float(ssim_bi)} vs {_fmt_float(ssim_me)}).")
        elif ssim_me > ssim_bi:
            parts.append(f"  Mean SSIM vs original: median leads ({_fmt_float(ssim_me)} vs {_fmt_float(ssim_bi)}).")
        else:
            parts.append(f"  Mean SSIM: tie ({_fmt_float(ssim_bi)}).")

        if psnr_bi > psnr_me:
            parts.append(f"  Mean PSNR: bilateral leads ({_fmt_float(psnr_bi)} dB vs {_fmt_float(psnr_me)} dB).")
        elif psnr_me > psnr_bi:
            parts.append(f"  Mean PSNR: median leads ({_fmt_float(psnr_me)} dB vs {_fmt_float(psnr_bi)} dB).")
        else:
            parts.append(f"  Mean PSNR: tie ({_fmt_float(psnr_bi)} dB).")

        if mse_bi < mse_me:
            parts.append(f"  Mean MSE vs original: bilateral lower (better) ({_fmt_float(mse_bi)} vs {_fmt_float(mse_me)}).")
        elif mse_me < mse_bi:
            parts.append(f"  Mean MSE vs original: median lower (better) ({_fmt_float(mse_me)} vs {_fmt_float(mse_bi)}).")
        else:
            parts.append(f"  Mean MSE: tie ({_fmt_float(mse_bi)}).")

        # Overall recommendation: prioritize accuracy, then SSIM
        score_bi = (acc_bi, ssim_bi, psnr_bi, -mse_bi)
        score_me = (acc_me, ssim_me, psnr_me, -mse_me)
        if score_bi > score_me:
            parts.append("Recommendation: bilateral filter for this configuration (accuracy, then SSIM, PSNR, MSE).")
        elif score_me > score_bi:
            parts.append("Recommendation: median filter for this configuration (accuracy, then SSIM, PSNR, MSE).")
        else:
            parts.append("Recommendation: both filters are effectively tied on the ranked metrics.")

        return "\n".join(parts)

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
