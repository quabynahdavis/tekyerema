"""Dataset handling and preprocessing for Tekyerema."""

import re
import tarfile
import urllib.request
from pathlib import Path

from .config import config

STARTER_PIDGIN = [
    "abeg send me the momo number now",
    "wetin dey happen for town today",
    "chale i no get data for my phone inside",
    "make we go chop waakye for junction",
    "how far my guy you dey house",
    "no wahala i go call you back later",
    "dem say the light go comot this evening",
    "i sabi say you go fit do am",
    "abeg help me check my account balance",
    "wetin be your name and where you dey stay",
    "the network dey do somehow since morning",
    "make you no forget say we get meeting tomorrow",
    "chale this traffic for accra today no be small",
    "i wan transfer some small money give my brother",
    "you don chop or you still dey work",
    "abeg tell am make e wait for me small",
    "na who send this message come my phone",
    "we go reach there before six oclock",
    "dis thing wey you talk make plenty sense",
    "i no fit come today because rain dey fall",
    "make everybody calm down we go sort am out",
    "how much be the last price for dis item",
    "abeg drop your location so i go fit find you",
    "dem don close the shop since five",
    "chale my battery don low die",
    "wetin you dey find for inside that bag",
    "i dey come right now make you no worry",
    "na true talk be that nobody fit deny am",
    "abeg check if the money don enter your momo",
    "make we start the work before time go",
    "i no sabi where dem keep the keys",
    "dis phone screen don crack badly",
    "how your side everybody dey fine",
    "abeg no vex i no see your missed call",
    "wetin make you late come class today",
    "chale the heat for dis room too much",
    "i go send you the file for whatsapp",
    "make you try come early tomorrow morning",
    "dem dey fix the road near circle",
    "na so life be sometimes e go better",
    "abeg lend me your charger small",
    "i wan buy credit for my mtn line",
    "wetin dey worry you make we talk",
    "chale i tire for all dis long queue",
    "make you check whether the door lock well",
    "i no get cash on me i go pay with momo",
    "dem say the exam go start by nine",
    "abeg call me when you reach station",
    "wetin be the password for the wifi",
    "na my paddy wey help me fix the laptop",
    "make we no waste time at all",
    "i dey go market go buy foodstuffs",
    "chale you do well thank you plenty",
    "abeg read the message well before you reply",
    "wetin happen wey make everybody dey shout",
    "i go meet you for campus gate",
    "dem no gree open the gate give us",
    "make you keep the change no need",
    "na small thing remain we go finish",
    "abeg confirm if you receive the alert",
]


def download_dataset() -> Path:
    """Download and extract FLORES-200 dataset if not present."""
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
    """Clean text, normalize Akan/Ewe open vowels, and lowercase."""
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = text.lower()
    # Normalize open vowels so ASCII-typed Twi ("sen") matches formal orthography ("sɛn")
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


def load_pidgin_data() -> list[str]:
    """Load local Pidgin corpus (creating starter file if missing) and upsample to balance."""
    pidgin_file = Path("data") / "pidgin.txt"
    pidgin_file.parent.mkdir(parents=True, exist_ok=True)
    if not pidgin_file.exists():
        pidgin_file.write_text("\n".join(STARTER_PIDGIN) + "\n", encoding="utf-8")

    raw = [clean_text(line) for line in pidgin_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = augment_chunks(raw)
    # Repeat chunks to roughly match FLORES-200 per-language sample count (~3,000)
    repeats = max(1, 3000 // max(1, len(chunks)))
    return chunks * repeats


def load_language_data(
    lang_code: str, splits: tuple[str, ...] | None = None
) -> list[str]:
    """Load and clean texts for a specific language."""
    if splits is None:
        splits = config.data.splits

    texts = []
    for split in splits:
        filepath = Path(config.data.dataset_dir) / split / f"{lang_code}.{split}"
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                cleaned = clean_text(line)
                if cleaned:
                    texts.append(cleaned)
    return texts


def prepare_training_data(
    lang_config=None, data_config=None
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Prepare training and test data for all languages plus Pidgin."""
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

    # Add Pidgin class
    pidgin_chunks = load_pidgin_data()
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