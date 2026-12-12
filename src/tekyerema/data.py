"""Dataset handling and preprocessing for Tekyerema."""

import os
import re
import tarfile
import urllib.request
from pathlib import Path
from typing import Generator

from .config import config


def download_dataset() -> Path:
    """Download and extract FLORES-200 dataset if not present.

    Returns:
        Path to the extracted dataset directory.
    """
    dataset_dir = Path(config.data.dataset_dir)
    archive_path = Path(config.data.archive_name)

    if dataset_dir.exists():
        return dataset_dir

    print("Downloading FLORES-200 dataset (~25MB)...")
    urllib.request.urlretrieve(config.data.url, archive_path)

    print("Extracting dataset...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall()

    return dataset_dir


def clean_text(text: str) -> str:
    """Clean text by removing URLs and normalizing whitespace.

    Args:
        text: Raw text string.

    Returns:
        Cleaned, lowercased text.
    """
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def augment_chunks(texts: list[str]) -> list[str]:
    """Augment texts by adding prefix/suffix chunks for short-query robustness.

    Args:
        texts: List of cleaned text strings.

    Returns:
        Augmented list of text chunks.
    """
    chunks = []
    for t in texts:
        words = t.split()
        chunks.append(t)
        if len(words) >= 6:
            chunks.append(" ".join(words[:4]))
            chunks.append(" ".join(words[-4:]))
    return chunks


def load_language_data(
    lang_code: str, splits: tuple[str, ...] | None = None
) -> list[str]:
    """Load and clean texts for a specific language.

    Args:
        lang_code: Language code (e.g., "twi_Latn").
        splits: Dataset splits to load. Defaults to config.data.splits.

    Returns:
        List of cleaned text strings.
    """
    if splits is None:
        splits = config.data.splits

    texts = []
    for split in splits:
        filepath = Path(config.data.dataset_dir) / \
            split / f"{lang_code}.{split}"
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                cleaned = clean_text(line)
                if cleaned:
                    texts.append(cleaned)
    return texts


def prepare_training_data(
    lang_config=None, data_config=None
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Prepare training and test data for all languages.

    Args:
        lang_config: LangConfig instance. Defaults to config.langs.
        data_config: DataConfig instance. Defaults to config.data.

    Returns:
        Tuple of (X_train, y_train, X_test, y_test).
    """
    if lang_config is None:
        lang_config = config.langs
    if data_config is None:
        data_config = config.data

    X_train, y_train, X_test, y_test = [], [], [], []

    print("Loading & cleaning Ghanaian language text...")
    for code in lang_config.codes:
        name = lang_config.langs[code]
        texts = load_language_data(code, data_config.splits)
        chunks = augment_chunks(texts)

        split_idx = int(len(chunks) * data_config.train_split_ratio)
        X_train.extend(chunks[:split_idx])
        y_train.extend([name] * split_idx)
        X_test.extend(chunks[split_idx:])
        y_test.extend([name] * (len(chunks) - split_idx))

    return X_train, y_train, X_test, y_test


def ensure_dataset() -> Path:
    """Ensure dataset is downloaded and extracted.

    Returns:
        Path to the dataset directory.
    """
    return download_dataset()


__all__ = [
    "download_dataset",
    "clean_text",
    "augment_chunks",
    "load_language_data",
    "prepare_training_data",
    "ensure_dataset",
]
