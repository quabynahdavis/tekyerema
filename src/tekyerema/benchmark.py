"""Benchmark and evaluation script for Tekyerema language identification."""

import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort

from .config import config


DEFAULT_SAMPLES = [
    "Me ma wo akye, wo ho te sen?",           # Twi
    "Ŋdi, aleke nèle?",                        # Ewe
    "Ojekoo, te oyɔɔ tɛŋŋ?",                   # Ga
    "Dasuba, wula ka a be?",                   # Dagbani
    "Ina kwana, yaya aiki?",                   # Hausa
    "Good morning, how is work going today?",  # English
    "Abeg send me the momo number now",        # Code-switched / Pidgin test
]

LABEL_NAMES = [
    "Twi", "Ewe", "Ga", "Dagbani", "Hausa", "English"
]


def load_session(model_path: Optional[Path] = None) -> ort.InferenceSession:
    """Load ONNX model session.

    Args:
        model_path: Path to INT8 model. Defaults to config.paths.int8_path.

    Returns:
        ONNX Runtime InferenceSession.
    """
    if model_path is None:
        model_path = config.paths.int8_path

    return ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )


def run_inference(
    session: ort.InferenceSession,
    texts: list[str],
    warmup: int = 1
) -> list[tuple[str, float, float]]:
    """Run inference on a list of texts.

    Args:
        session: ONNX Runtime session.
        texts: List of input texts.
        warmup: Number of warmup runs.

    Returns:
        List of (predicted_label, confidence, latency_ms) tuples.
    """
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]

    # Warmup
    for _ in range(warmup):
        _ = session.run(
            output_names, {input_name: np.array([["test"]], dtype=object)})

    results = []
    for text in texts:
        inp = np.array([[text.lower()]], dtype=object)
        t0 = time.perf_counter()
        # session.run returns a list of outputs
        outputs = session.run(output_names, {input_name: inp})
        ms = (time.perf_counter() - t0) * 1000

        # outputs[0] is labels, outputs[1] is probabilities
        labels = np.array(outputs[0])
        probs = np.array(outputs[1])

        pred_label = str(labels[0])
        confidence = float(np.max(probs[0]))

        results.append((pred_label, confidence, ms))

    return results


def format_results(results: list[tuple[str, float, float]], texts: list[str]) -> None:
    """Print formatted benchmark results.

    Args:
        results: List of (label, confidence, latency_ms) tuples.
        texts: Original input texts.
    """
    print(f"{'Input Phrase':<42} | {'Pred':<8} | {'Conf':<6} | {'Latency':<9} | Status")
    print("-" * 92)

    for text, (label, conf, latency) in zip(texts, results):
        status = "CONFIDENT" if conf >= 0.65 else "UNCERTAIN / CODE-SWITCH"
        print(f"{text:<42} | {label:<8} | {conf:>5.1%} | {latency:>6.2f} ms | {status}")


def main(
    model_path: Optional[Path] = None,
    samples: Optional[list[str]] = None,
    warmup: int = 1
) -> None:
    """Main benchmark execution.

    Args:
        model_path: Optional path to INT8 model.
        samples: Optional list of test samples.
        warmup: Number of warmup runs.
    """
    session = load_session(model_path)
    test_samples = samples or DEFAULT_SAMPLES

    results = run_inference(session, test_samples, warmup)
    format_results(results, test_samples)


if __name__ == "__main__":
    main()
