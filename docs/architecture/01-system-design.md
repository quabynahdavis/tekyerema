# System Architecture

## Overview

Tekyerema is a low-latency, compact language identification engine tailored for Ghanaian languages and English. It classifies text strings into one of six language categories to route requests in multilingual speech or translation pipelines.

## Architectural Layers

```
┌────────────────────────────────────────────────────────┐
│                   Consumer Layer                       │
│    (FastAPI / CLI / Offline Edge / Speech Pipeline)    │
└───────────────────────────┬────────────────────────────┘
                            │ Raw Text
                            ▼
┌────────────────────────────────────────────────────────┐
│                   Inference Engine                     │
│         ONNX Runtime (`onnxruntime` / INT8)            │
│  ┌─────────────────────────┐  ┌─────────────────────┐  │
│  │   TF-IDF String Ingest  │  │  Linear Classifier  │  │
│  │   (char_wb n-grams)     │─▶│   (Multi-Class SGD) │  │
│  └─────────────────────────┘  └─────────────────────┘  │
└───────────────────────────┬────────────────────────────┘
                            │ Predicted ISO Tag & Scores
                            ▼
┌────────────────────────────────────────────────────────┐
│                   Downstream Tasks                     │
│        (ASR Router / Translation / Dispatcher)         │
└────────────────────────────────────────────────────────┘
```

## Key Modules

1. **[`config.py`](src/tekyerema/config.py)**: Strongly-typed, immutable dataclasses structuring dataset sources, n-gram bounds, hyper-parameters, opset targets, and model artifact locations.
2. **[`data.py`](src/tekyerema/data.py)**: Dataset download, extraction, text cleaning, augmentation, and train/test splitting utilities.
3. **[`model.py`](src/tekyerema/model.py)**: Pipeline construction (TF-IDF + SGD) and training orchestration.
4. **[`export.py`](src/tekyerema/export.py)**: ONNX conversion via `skl2onnx` and dynamic INT8 quantization via `onnxruntime`.
5. **[`train.py`](src/tekyerema/train.py)**: High-level training entrypoint orchestrating data, model, and export.
6. **[`benchmark.py`](src/tekyerema/benchmark.py)**: Benchmarking and latency profiling utility evaluating ONNX execution speed and correctness against known inputs.

## Design Decisions

- **Character n-grams with Word Boundaries (`char_wb`)**: Substantially more resilient to low-resource spelling variations, prefixes, suffixes, and morphological permutations common in Kwa and Gur languages.
- **Dynamic INT8 Quantization**: Reduces runtime memory footprint to under 1.5MB and drops CPU evaluation latency without requiring static calibration sets.
- **ONNX End-to-End Pipeline**: Encapsulates string tokenization and numerical categorization within a single serializable computation graph.