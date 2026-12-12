"""Pipeline construction and model training for Tekyerema."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

from .config import config


def create_pipeline(vectorizer_cfg=None, classifier_cfg=None) -> Pipeline:
    """Create a scikit-learn pipeline for language identification.

    Args:
        vectorizer_cfg: VectorizerConfig instance. Defaults to config.vectorizer.
        classifier_cfg: ClassifierConfig instance. Defaults to config.classifier.

    Returns:
        A Pipeline containing TfidfVectorizer and SGDClassifier.
    """
    if vectorizer_cfg is None:
        vectorizer_cfg = config.vectorizer
    if classifier_cfg is None:
        classifier_cfg = config.classifier

    return Pipeline([
        ("vectorizer", TfidfVectorizer(**vectorizer_cfg.__dict__)),
        ("clf", SGDClassifier(**classifier_cfg.__dict__))
    ])


def train_model(
    X_train: list[str], y_train: list[str], pipeline: Pipeline | None = None
) -> Pipeline:
    """Train the language identification pipeline.

    Args:
        X_train: List of training texts.
        y_train: List of training labels.
        pipeline: Optional pre-constructed pipeline.

    Returns:
        The fitted Pipeline.
    """
    if pipeline is None:
        pipeline = create_pipeline()

    print("Training multilingual router on CPU...")
    pipeline.fit(X_train, y_train)

    return pipeline


__all__ = ["create_pipeline", "train_model"]
