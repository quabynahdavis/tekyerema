"""ONNX export and quantization for Tekyerema."""

import json
import os
from pathlib import Path
import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.pipeline import Pipeline

from .config import config


def save_vectorizer_artifacts(pipeline: Pipeline, vocab_path: str | Path) -> Path:
    """Save compact character n-gram vocabulary and IDF weights for pure-NumPy inference."""
    vectorizer = pipeline.named_steps["vectorizer"]
    vocab_path = Path(vocab_path)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "ngram_range": list(vectorizer.ngram_range),
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "vocab": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.astype(np.float32).tolist(),
    }
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    return vocab_path


def convert_to_onnx(
    pipeline: Pipeline, onnx_cfg=None, output_path: str | Path | None = None
) -> Path:
    """Convert the fitted SGDClassifier step to ONNX format."""
    if onnx_cfg is None:
        onnx_cfg = config.onnx
    if output_path is None:
        output_path = config.paths.fp32_path

    vectorizer = pipeline.named_steps["vectorizer"]
    clf = pipeline.named_steps["clf"]
    num_features = len(vectorizer.vocabulary_)

    initial_type = [("features", FloatTensorType([None, num_features]))]
    onnx_model = convert_sklearn(
        clf,
        initial_types=initial_type,
        target_opset=onnx_cfg.target_opset,
        options={id(clf): {"zipmap": onnx_cfg.zipmap}},
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    return output_path


def quantize_model(
    fp32_path: str | Path, int8_path: str | Path | None = None, weight_type=None
) -> Path:
    """Apply dynamic INT8 quantization to the classifier ONNX model."""
    if int8_path is None:
        int8_path = config.paths.int8_path
    if weight_type is None:
        weight_type = QuantType.QInt8

    int8_path = Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)

    quantize_dynamic(fp32_path, int8_path, weight_type=weight_type)
    return int8_path


def export_pipeline(
    pipeline: Pipeline,
    fp32_path: str | Path | None = None,
    int8_path: str | Path | None = None,
    onnx_cfg=None,
    weight_type=None,
) -> tuple[Path, Path]:
    """Export vectorizer vocabulary, FP32 classifier ONNX, and INT8 quantized ONNX."""
    vocab_path = Path(config.paths.models_dir) / "vocab.json"
    save_vectorizer_artifacts(pipeline, vocab_path)

    fp32 = convert_to_onnx(pipeline, onnx_cfg, fp32_path)
    int8 = quantize_model(fp32, int8_path, weight_type)

    onnx_mb = os.path.getsize(int8) / (1024 * 1024)
    vocab_mb = os.path.getsize(vocab_path) / (1024 * 1024)
    print(f"\nSUCCESS! Saved {int8} ({onnx_mb:.2f} MB) + {vocab_path} ({vocab_mb:.2f} MB)")

    return fp32, int8


__all__ = ["save_vectorizer_artifacts", "convert_to_onnx", "quantize_model", "export_pipeline"]