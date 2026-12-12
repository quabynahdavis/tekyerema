"""Dataset handling and preprocessing for Tekyerema."""

import re
import tarfile
import urllib.request
from pathlib import Path

from .config import config


def download_dataset() -> Path:
    """Download and extract FLORES-200 dataset if not present."""
    dataset_dir = Path(config.data.dataset_dir)
    archive_path = Path(config.data.archive_name)

    if dataset_dir.exists():
        return dataset_dir

    print("Downloading FLORES-200 dataset (~25MB)...")
    urllib.request.urlretrieve(config.data.url, archive_path)

    print("Extracting FLORES-200...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall()

    return dataset_dir


def clean_text(text: str) -> str:
    """Clean text, normalize open vowels, and lowercase."""
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = text.lower()
    # Normalize open vowels so ASCII-typed text matches formal orthography
    text = text.replace("ɛ", "e").replace("ɔ", "o")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def augment_chunks(texts: list[str]) -> list[str]:
    """Augment texts by adding prefix/suffix chunks for short-query robustness."""
    chunks = []
    for t in texts:
        words = t.split()
        chunks.append(t)
        if len(words) >= 6:
            chunks.append(" ".join(words[:4]))
            chunks.append(" ".join(words[-4:]))
    return chunks


def load_pidgin_data(target_chunks: int | None = None) -> list[str]:
    """Load local cleaned Pidgin corpus and balance to target chunk count."""
    if target_chunks is None:
        target_chunks = config.pidgin.target_chunks

    pidgin_file = Path(config.pidgin.data_file)
    if not pidgin_file.exists():
        return []

    raw = [
        clean_text(line)
        for line in pidgin_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunks = augment_chunks(raw)
    repeats = max(1, target_chunks // max(1, len(chunks)))
    return chunks * repeats


def load_language_data(
    lang_code: str, splits: tuple[str, ...] | None = None
) -> list[str]:
    """Load and clean texts for a specific language."""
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
    lang_config=None, data_config=None, pidgin_config=None
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Prepare balanced training and test data across all 5 FLORES languages + Pidgin."""
    if lang_config is None:
        lang_config = config.langs
    if data_config is None:
        data_config = config.data
    if pidgin_config is None:
        pidgin_config = config.pidgin

    X_train, y_train, X_test, y_test = [], [], [], []

    # FLORES-200 available languages (Twi, Ewe, Hausa, English)
    flores_langs = {"twi_Latn", "ewe_Latn", "hau_Latn", "eng_Latn"}

    print("Loading & cleaning FLORES-200 languages (Twi, Ewe, Hausa, English)...")
    for code in lang_config.codes:
        if code not in flores_langs:
            continue
        name = lang_config.langs[code]
        texts = load_language_data(code, data_config.splits)
        chunks = augment_chunks(texts)

        split_idx = int(len(chunks) * data_config.train_split_ratio)
        X_train.extend(chunks[:split_idx])
        y_train.extend([name] * split_idx)
        X_test.extend(chunks[split_idx:])
        y_test.extend([name] * (len(chunks) - split_idx))

    print("Adding Pidgin class...")
    pidgin_chunks = load_pidgin_data(target_chunks=pidgin_config.target_chunks)
    if pidgin_chunks:
        p_split = int(len(pidgin_chunks) * data_config.train_split_ratio)
        X_train.extend(pidgin_chunks[:p_split])
        y_train.extend(["Pidgin"] * p_split)
        X_test.extend(pidgin_chunks[p_split:])
        y_test.extend(["Pidgin"] * (len(pidgin_chunks) - p_split))

    return X_train, y_train, X_test, y_test


def ensure_dataset() -> Path:
    """Ensure dataset is downloaded and extracted."""
    return download_dataset()


__all__ = [
    "download_dataset",
    "clean_text",
    "augment_chunks",
    "load_pidgin_data",
    "load_language_data",
    "prepare_training_data",
    "ensure_dataset",
]
