"""Dataset loading and stratified low-resource sampling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass
class TextDataset:
    train_texts: List[str]
    train_labels: List[int]
    test_texts: List[str]
    test_labels: List[int]
    label_names: List[str]


def load_sst2() -> TextDataset:
    """Load GLUE/SST-2 from Hugging Face datasets.

    GLUE's official test labels are hidden, so this project uses the validation
    split as the held-out evaluation set.
    """
    from datasets import load_dataset

    ds = load_dataset("glue", "sst2")
    train = ds["train"]
    valid = ds["validation"]
    return TextDataset(
        train_texts=list(train["sentence"]),
        train_labels=[int(x) for x in train["label"]],
        test_texts=list(valid["sentence"]),
        test_labels=[int(x) for x in valid["label"]],
        label_names=["negative", "positive"],
    )


def stratified_fraction(
    texts: List[str],
    labels: List[int],
    fraction: float,
    seed: int,
    max_samples: Optional[int] = None,
) -> tuple[List[str], List[int]]:
    """Create a stratified subset of the training data."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")

    x = np.array(texts, dtype=object)
    y = np.array(labels, dtype=int)

    if fraction < 1.0:
        x_sub, _, y_sub, _ = train_test_split(
            x,
            y,
            train_size=fraction,
            stratify=y,
            random_state=seed,
        )
    else:
        x_sub, y_sub = x, y

    if max_samples is not None and len(x_sub) > max_samples:
        x_sub, _, y_sub, _ = train_test_split(
            x_sub,
            y_sub,
            train_size=max_samples,
            stratify=y_sub,
            random_state=seed,
        )

    return list(x_sub), [int(v) for v in y_sub]
