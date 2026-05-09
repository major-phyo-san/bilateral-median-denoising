"""Expected on-disk layout for labeled ultrasound subsets."""

from __future__ import annotations

from pathlib import Path

CLASS_NEGATIVE_PREG = "negative-preg"
CLASS_POSITIVE_PREG = "positive-preg"
SPLIT_TRAIN = "train"
SPLIT_TEST = "test"
SPLIT_VALIDATION = "validation"

SPLITS: tuple[str, ...] = (SPLIT_TRAIN, SPLIT_TEST, SPLIT_VALIDATION)
CLASS_FOLDERS: tuple[str, ...] = (CLASS_NEGATIVE_PREG, CLASS_POSITIVE_PREG)


def validate_dataset_root(root: Path) -> list[str]:
    """
    Ensure root contains each class folder, and each class folder contains
    train/, test/, and validation/. Returns empty list if valid; otherwise
    concise problem descriptions.
    """
    issues: list[str] = []
    if not root.is_dir():
        return ["Dataset path is not a directory."]

    for cls in CLASS_FOLDERS:
        cls_path = root / cls
        if not cls_path.is_dir():
            issues.append(f'Missing folder "{cls}/"')
            continue
        for split in SPLITS:
            split_path = cls_path / split
            if not split_path.is_dir():
                issues.append(f'Missing folder "{cls}/{split}/"')
    return issues
