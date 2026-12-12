# Component Diagram

## Component Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Package: tekyerema                            │
│                                                                         │
│  ┌─────────────────────────┐                                            │
│  │    tekyerema.config     │◀────────────────────────┐                  │
│  │  - DataConfig           │                         │                  │
│  │  - LangConfig           │                         │                  │
│  │  - VectorizerConfig     │                         │                  │
│  │  - ClassifierConfig     │                         │                  │
│  │  - ONNXConfig           │                         │                  │
│  │  - QuantizationConfig   │                         │                  │
│  │  - PathConfig           │                         │                  │
│  └───────────▲─────────────┘                         │                  │
│              │                                       │                  │
│              ├───────────────────┬───────────────────┼──────────────┐   │
│              │                   │                   │              │   │
│  ┌───────────┴───────────┐ ┌─────┴─────────────┐ ┌───┴──────────┐   │   │
│  │    tekyerema.data     │ │  tekyerema.model  │ │tekyerema.    │   │   │
│  │  - ensure_dataset()   │ │  - create_        │ │export        │   │   │
│  │  - clean_text()       │ │    pipeline()     │ │- convert_to_ │   │   │
│  │  - augment_chunks()   │ │  - train_model()  │ │  onnx()      │   │   │
│  │  - prepare_training_  │ └─────────▲─────────┘ │- quantize_   │   │   │
│  │    data()             │           │           │  model()     │   │   │
│  └───────────▲───────────┘           │           │- export_     │   │   │
│              │                       │           │  pipeline()  │   │   │
│              │                       │           └───┬──────────┘   │   │
│              │                       │               │              │   │
│              └───────────┐           │               │ creates      │   │
│                          │           │               ▼              │   │
│                    ┌─────┴───────────┴──┐      ┌─────────────────┐  │   │
│                    │  tekyerema.train   │      │ ONNX Artifacts  │  │   │
│                    │  - main()          │      │ - *_fp32.onnx   │  │   │
│                    └────────────────────┘      │ - *_int8.onnx   │  │   │
│                                                └────────▲────────┘  │   │
│                                                         │           │   │
│  ┌──────────────────────────────────────────┐           │ reads     │   │
│  │           tekyerema.benchmark            │───────────┘           │   │
│  │  - load_session()                        │                       │   │
│  │  - run_inference()                       │                       │   │
│  │  - format_results()                      │                       │   │
│  └──────────────────────────────────────────┘                       │   │
└─────────────────────────────────────────────────────────────────────────┘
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
| [`src/tekyerema/data.py`](src/tekyerema/data.py:1) | Dataset retrieval, pre-processing, and augmentation | Train/Test text splits |
| [`src/tekyerema/model.py`](src/tekyerema/model.py:1) | Scikit-learn Pipeline instantiation and fitting | Fitted Pipeline instance |
| [`src/tekyerema/export.py`](src/tekyerema/export.py:1) | ONNX graph conversion and INT8 quantization | Serialized ONNX binaries |
| [`src/tekyerema/train.py`](src/tekyerema/train.py:1) | Training orchestration entrypoint | High-level execution & report |
| [`src/tekyerema/benchmark.py`](src/tekyerema/benchmark.py:1) | Performance benchmarking and inference checks | Timing metrics, reports |
| [`src/tekyerema/__init__.py`](src/tekyerema/__init__.py:1) | Package namespace & primary CLI entry point | CLI greetings/help |