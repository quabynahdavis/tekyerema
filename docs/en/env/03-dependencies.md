# Dependencies Reference

## Core Dependencies

| Package | Minimum Version | Purpose |
|---------|-----------------|---------|
| `numpy` | `>=1.26.0` | Tensor manipulation and array data structures |
| `scikit-learn` | `>=1.3.0` | Pipeline construction, TF-IDF vectorization, SGD classifier |
| `onnxruntime` | `>=1.16.0` | Execution runtime for ONNX graph & dynamic quantization engine |
| `skl2onnx` | `>=1.15.0` | Converter library translating Scikit-Learn pipelines to ONNX graphs |
| `onnx` | `>=1.23.2` | Core ONNX spec definitions, type checkers, & proto utilities |

## Dependency Graph

```
tekyerema
├── numpy (>=1.26.0)
├── scikit-learn (>=1.3.0)
│   ├── numpy
│   ├── scipy
│   └── joblib
├── skl2onnx (>=1.15.0)
│   ├── numpy
│   ├── scipy
│   ├── scikit-learn
│   ├── onnx
│   └── protobuf
├── onnx (>=1.23.2)
│   ├── numpy
│   └── protobuf
└── onnxruntime (>=1.16.0)
    ├── flatbuffers
    ├── numpy
    ├── packaging
    ├── protobuf
    └── sympy / colorama
```

## Build Dependencies

Defined in `pyproject.toml` under `[build-system]`:

- `uv_build>=0.13.14,<0.14.0`: Lightweight build backend for wheel and source distribution packaging.

## Pinning & Lockfile

Exact dependency versions are locked in `uv.lock`. When installing dependencies, use `uv sync` to ensure exact reproduction of the validated environment.