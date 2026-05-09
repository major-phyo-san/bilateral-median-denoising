"""Interface contracts for the analysis pipeline (Dependency Inversion)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DatasetLoaderProtocol(Protocol):
    def load(self, root: Path) -> Any: ...


@runtime_checkable
class PreprocessorProtocol(Protocol):
    def preprocess(self, dataset: Any) -> Any: ...


@runtime_checkable
class DenoiserProtocol(Protocol):
    def denoise(self, images: Any) -> Any: ...


@runtime_checkable
class FeatureExtractorProtocol(Protocol):
    def extract(self, images: Any) -> Any: ...


@runtime_checkable
class KnnClassifierProtocol(Protocol):
    def fit(self, features: Any, labels: Any) -> None: ...
    def evaluate(self, features: Any, labels: Any) -> dict[str, float]: ...
    def predict(self, features: Any) -> Any: ...


@runtime_checkable
class MetricsCalculatorProtocol(Protocol):
    def image_quality_metrics(self, reference: Any, denoised: Any) -> dict[str, float]: ...
