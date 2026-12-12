# Component Diagram

## Component Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Package: tekyerema                        │
│                                                              │
│  ┌─────────────────────────┐      ┌───────────────────────┐  │
│  │      tekyerema.config   │◀──── │    tekyerema.train    │  │
│  │   - DataConfig          │      │  - clean_text()       │  │
│  │   - LangConfig          │      │  - augment_data()     │  │
│  │   - VectorizerConfig    │      │  - build_pipeline()   │  │
│  │   - ClassifierConfig    │      │  - export_onnx()      │  │
│  │   - ONNXConfig          │      │  - quantize()         │  │
│  │   - QuantizationConfig  │      └───────────┬───────────┘  │
│  │   - PathConfig          │                  │              │
│  │   - Config (root)       │                  │ creates      │
│  └─────────────────────────┘                  ▼              │
│               ▲                   ┌───────────────────────┐  │
│               │                   │  ONNX Model Artifacts │  │
│               │                   │  - *_fp32.onnx        │  │
│               │                   │  - *_int8.onnx        │  │
│  ┌────────────┴────────────┐      └───────────▲───────────┘  │
│  │   tekyerema.benchmark   │                  │ reads        │
│  │   - load_onnx_session() │──────────────────┘              │
│  │   - profile_latency()   │                                 │
│  │   - evaluate_accuracy() │                                 │
│  └─────────────────────────┘                                 │
└──────────────────────────────────────────────────────────────┘
```

## Dependencies & External Interfaces

```
tekyerema
  │
  ├── numpy (>=1.26.0) ─────────── Array operations, numeric casting
  ├── scikit-learn (>=1.3.0) ───── TfidfVectorizer, SGDClassifier, Pipeline
  ├── skl2onnx (>=1.15.0) ──────── Pipeline serialization to ONNX
  ├── onnx (>=1.23.2) ──────────── ONNX proto models & validation
  └── onnxruntime (>=1.16.0) ───── Dynamic INT8 quantization & CPU inference
```

## Module Responsibilities

| Module | Primary Duty | Outputs |
|--------|--------------|---------|
| [`src/tekyerema/config.py`](src/tekyerema/config.py:1) | Centralized, typed configuration parameters | Config dataclass instances |
| [`src/tekyerema/train.py`](src/tekyerema/train.py:1) | Dataset fetching, training, export, and quantization | ONNX models (`models/*.onnx`) |
| [`src/tekyerema/benchmark.py`](src/tekyerema/benchmark.py:1) | Performance benchmarking and inference checks | Timing metrics, reports |
| [`src/tekyerema/__init__.py`](src/tekyerema/__init__.py:1) | Package namespace & primary CLI entry point | CLI greetings/help |