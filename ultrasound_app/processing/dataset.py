from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ultrasound_app.core.dataset_layout import (
    CLASS_NEGATIVE_PREG,
    CLASS_POSITIVE_PREG,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
)
from ultrasound_app.processing.image_io import list_images_in_dir, read_grayscale


@dataclass
class SplitData:
    """One split (e.g. train): parallel lists of paths, grayscale images (pre-resize raw), labels (0 neg, 1 pos)."""

    paths: list[Path]
    images: list[np.ndarray]
    labels: np.ndarray


def _load_split_folder(
    root: Path,
    split_name: str,
    log: Callable[[str], None],
) -> SplitData:
    paths: list[Path] = []
    images: list[np.ndarray] = []
    labels: list[int] = []

    for class_dir, label in (
        (CLASS_NEGATIVE_PREG, 0),
        (CLASS_POSITIVE_PREG, 1),
    ):
        folder = root / class_dir / split_name
        for p in list_images_in_dir(folder):
            gray = read_grayscale(p)
            if gray is None:
                log(f"Skip (unreadable): {p}")
                continue
            paths.append(p)
            images.append(gray)
            labels.append(label)

    return SplitData(paths=paths, images=images, labels=np.asarray(labels, dtype=np.int64))


def load_all_splits(root: Path, log: Callable[[str], None]) -> dict[str, SplitData]:
    return {
        SPLIT_TRAIN: _load_split_folder(root, SPLIT_TRAIN, log),
        SPLIT_VALIDATION: _load_split_folder(root, SPLIT_VALIDATION, log),
        SPLIT_TEST: _load_split_folder(root, SPLIT_TEST, log),
    }
