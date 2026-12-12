# Tɛkyerɛma

Offline, sub-millisecond language identification for Ghanaian languages (`Twi`, `Ewe`, `Ga`, `Dagbani`, `Hausa`, `English`). Packaged as a single ~2MB INT8 ONNX binary for edge and low-resource CPUs.

## Why Tɛkyerɛma?

* **Zero Cloud / Zero Data:** Runs 100% locally via ONNX Runtime.
* **No External Tokenizers:** Character n-gram vectorization is compiled directly into the `.onnx` graph.
* **Code-Switch Aware:** Flags uncertain/mixed-language inputs using probability thresholds.
* **Hardware Tested:** Built and benchmarked on an Intel Core i3 with 8GB RAM.

## Setup & Execution

```bash
git clone https://github.com/<your-username>/tekyerema.git
cd tekyerema
uv sync
```

**Train & export the INT8 ONNX model:**
```bash
uv run train_router.py
```

**Run local inference benchmarks:**
```bash
uv run test_router.py
```

## Structure

```text
├── models/             # Exported ~2MB INT8 ONNX model
├── train_router.py     # Dataset preparation, training, and quantization
├── test_router.py      # Local CPU latency and confidence test suite
├── pyproject.toml      # Project configuration
└── uv.lock             # Locked dependency graph
```

## Data & License

Trained on open-source parallel sentences from Meta's [FLORES-200](https://github.com/facebookresearch/flores) dataset. Released under an open-source license for public digital infrastructure.