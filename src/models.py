"""Model training and evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import embed_distilbert


@dataclass
class EvalResult:
    accuracy: float
    macro_f1: float

    def as_dict(self) -> Dict[str, float]:
        return {"accuracy": self.accuracy, "macro_f1": self.macro_f1}


def evaluate_predictions(y_true: List[int], y_pred: np.ndarray) -> EvalResult:
    return EvalResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro")),
    )


def train_eval_tfidf_lr(
    train_texts: List[str],
    train_labels: List[int],
    test_texts: List[str],
    test_labels: List[int],
    seed: int,
    max_features: int = 50000,
) -> EvalResult:
    clf = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=max_features,
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "lr",
                LogisticRegression(
                    solver="liblinear",
                    C=4.0,
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )
    clf.fit(train_texts, train_labels)
    pred = clf.predict(test_texts)
    return evaluate_predictions(test_labels, pred)


def train_eval_distilbert_lr(
    train_texts: List[str],
    train_labels: List[int],
    test_texts: List[str],
    test_labels: List[int],
    seed: int,
    model_name: str = "distilbert-base-uncased",
    batch_size: int = 32,
    max_length: int = 128,
    cache_dir: str = "outputs/cache",
    device: str | None = None,
) -> EvalResult:
    x_train = embed_distilbert(
        train_texts,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        cache_dir=cache_dir,
        device=device,
    )
    x_test = embed_distilbert(
        test_texts,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        cache_dir=cache_dir,
        device=device,
    )

    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    solver="lbfgs",
                    C=1.0,
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )
    clf.fit(x_train, train_labels)
    pred = clf.predict(x_test)
    return evaluate_predictions(test_labels, pred)
