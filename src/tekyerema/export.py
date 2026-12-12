"""ONNX export and quantization for Tekyerema."""

import os
from pathlib import Path
from onnxruntime.quantization import QuantType, quantize_dynamic
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType
from sklearn.pipeline import Pipeline

from .config import config


def convert_to_onnx(
    pipeline: Pipeline, onnx_cfg=None, output_path: str | Path | None = None
) -> Path:
    """Convert sklearn pipeline to ONNX format.

    Args:
        pipeline: Fitted sklearn Pipeline.
        onnx_cfg: ONNXConfig instance. Defaults to config.onnx.
        output_path: Optional output path. Defaults to config.paths.fp32_path.

    Returns:
        Path to the saved ONNX model.
    """
    if onnx_cfg is None:
        onnx_cfg = config.onnx
    if output_path is None:
        output_path = config.paths.fp32_path

    initial_type = [("input", StringTensorType([None, 1]))]
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_type,
        target_opset=onnx_cfg.target_opset,
        options={id(pipeline): {"zipmap": onnx_cfg.zipmap}}
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    return output_path


def quantize_model(
    fp32_path: str | Path, int8_path: str | Path | None = None, weight_type: str | None = None
) -> Path:
    """Apply dynamic INT8 quantization to an ONNX model.

    Args:
        fp32_path: Path to the FP32 ONNX model.
        int8_path: Optional output path. Defaults to config.paths.int8_path.
        weight_type: Quantization weight type. Defaults to QuantType.QInt8.

    Returns:
        Path to the quantized ONNX model.
    """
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
    weight_type: str | None = None
) -> tuple[Path, Path]:
    """Full export pipeline: convert to ONNX and quantize.

    Args:
        pipeline: Fitted sklearn Pipeline.
        fp32_path: Optional FP32 output path. Defaults to config.paths.fp32_path.
        int8_path: Optional INT8 output path. Defaults to config.paths.int8_path.
        onnx_cfg: ONNXConfig instance. Defaults to config.onnx.
        weight_type: Quantization weight type. Defaults to QuantType.QInt8.

    Returns:
        Tuple of (fp32_path, int8_path).
    """
    fp32 = convert_to_onnx(pipeline, onnx_cfg, fp32_path)
    int8 = quantize_model(fp32, int8_path, weight_type)

    size_mb = os.path.getsize(int8) / (1024 * 1024)
    print(f"\nSUCCESS! Saved {int8} ({size_mb:.2f} MB)")

    return fp32, int8


__all__ = ["convert_to_onnx", "quantize_model", "export_pipeline"]
