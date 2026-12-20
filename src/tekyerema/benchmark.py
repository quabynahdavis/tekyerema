"""Benchmark and evaluation script for Tekyerema language identification."""

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort

from .config import ConfidenceConfig, config


DEFAULT_SAMPLES = [
    "Me ma wo akye, wo ho te sen?",           # Twi (ASCII spelling)
    "Mema wo akye, wo ho te sɛn?",            # Twi (Formal orthography)
    "Ŋdi, aleke nèle?",                        # Ewe
    "Ojekoo, te oyɔɔ tɛŋŋ?",                   # Ga
    "Dasuba, wula ka a be?",                   # Dagbani
    "Ina kwana, yaya aiki?",                   # Hausa
    "Good morning, how is work going today?",  # English
    "Abeg send me the momo number now",        # Pidgin
    "Chale please send the file before 5pm",   # Code-switched Pidgin/English
]

class CharWbVectorizer:
    """Zero-dependency NumPy replica of scikit-learn's char_wb TfidfVectorizer."""

    def __init__(self, vocab_path: Path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.min_n, self.max_n = data["ngram_range"]
        self.sublinear_tf: bool = data["sublinear_tf"]
        self.vocab: dict[str, int] = data["vocab"]
        self.idf = np.array(data["idf"], dtype=np.float32)
        self.num_features = len(self.idf)

    def transform(self, text: str) -> np.ndarray:
        text = re.sub(r"http\S+|www\.\S+", "", text).lower()
        text = text.replace("ɛ", "e").replace("ɔ", "o")
        text = re.sub(r"\s+", " ", text).strip()

        counts: Counter[int] = Counter()
        for word in text.split():
            padded = f" {word} "
            length = len(padded)
            for n in range(self.min_n, self.max_n + 1):
                for i in range(length - n + 1):
                    idx = self.vocab.get(padded[i: i + n])
                    if idx is not None:
                        counts[idx] += 1

        vec = np.zeros((1, self.num_features), dtype=np.float32)
        if not counts:
            return vec

        indices = np.fromiter(counts.keys(), dtype=np.int64)
        tf = np.fromiter(counts.values(), dtype=np.float32)
        if self.sublinear_tf:
            tf = 1.0 + np.log(tf)

        weighted = tf * self.idf[indices]
        norm = math.sqrt(float(np.dot(weighted, weighted)))
        if norm > 0.0:
            weighted /= norm

        vec[0, indices] = weighted
        return vec


def load_session(
    model_path: Optional[Path] = None,
) -> tuple[ort.InferenceSession, CharWbVectorizer]:
    """Load quantized ONNX model session and character n-gram vectorizer."""
    if model_path is None:
        model_path = config.paths.int8_path

    vocab_path = Path(model_path).parent / "vocab.json"
    vectorizer = CharWbVectorizer(vocab_path)
    session = ort.InferenceSession(str(model_path), providers=[
                                   "CPUExecutionProvider"])
    return session, vectorizer


def run_inference(
    session: ort.InferenceSession,
    vectorizer: CharWbVectorizer,
    texts: list[str],
    warmup: int = 2,
) -> list[tuple[str, float, float]]:
    """Run end-to-end preprocessing + ONNX inference and measure latency."""
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]

    # Warmup
    dummy = np.zeros((1, vectorizer.num_features), dtype=np.float32)
    for _ in range(warmup):
        session.run(output_names, {input_name: dummy})

    results = []
    for text in texts:
        t0 = time.perf_counter()
        features = vectorizer.transform(text)
        outputs = session.run(output_names, {input_name: features})
        ms = (time.perf_counter() - t0) * 1000

        # outputs is a list: [labels, probabilities]
        labels = np.array(outputs[0])
        probs = np.array(outputs[1])

        pred_label = str(labels[0])
        confidence = float(np.max(probs[0]))
        results.append((pred_label, confidence, ms))

    return results


def format_results(
    results: list[tuple[str, float, float]],
    texts: list[str],
    confidence_cfg: ConfidenceConfig | None = None,
) -> None:
    """Print formatted benchmark results."""
    if confidence_cfg is None:
        confidence_cfg = config.confidence
    threshold = confidence_cfg.threshold

    print(f"{'Input Phrase':<42} | {'Pred':<8} | {'Conf':<6} | {'Latency':<9} | Status")
    print("-" * 92)

    for text, (label, conf, latency) in zip(texts, results):
        status = "CONFIDENT" if conf >= threshold else "UNCERTAIN / CODE-SWITCH"
        print(f"{text:<42} | {label:<8} | {conf:>5.1%} | {latency:>6.2f} ms | {status}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark Tekyerema language identification model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "texts",
        nargs="*",
        help="Text samples to classify (if empty, runs default samples)",
    )
    parser.add_argument(
        "-m", "--model",
        type=Path,
        default=None,
        help="Path to quantized ONNX model",
    )
    parser.add_argument(
        "-w", "--warmup",
        type=int,
        default=2,
        help="Number of warmup runs",
    )
    return parser.parse_args()


def main(
    model_path: Optional[Path] = None,
    samples: Optional[list[str]] = None,
    warmup: int = 2,
) -> None:
    """Main benchmark execution."""
    session, vectorizer = load_session(model_path)
    test_samples = samples or DEFAULT_SAMPLES

    results = run_inference(session, vectorizer, test_samples, warmup)
    format_results(results, test_samples)


if __name__ == "__main__":
    args = parse_args()
    main(
        model_path=args.model,
        samples=args.texts if args.texts else None,
        warmup=args.warmup,
    )
