# Tɛkyerɛma

Offline, sub-millisecond language identification for Ghanaian languages (`Twi`, `Ewe`, `Ga`, `Dagbani`, `Hausa`, `English`). Packaged as a single ~2MB INT8 ONNX binary for edge and low-resource CPUs.

## Why Tɛkyerɛma?

* **Zero Cloud / Zero Data:** Runs 100% locally via ONNX Runtime.
* **No External Tokenizers:** Character n-gram vectorization is compiled directly into the `.onnx` graph.
* **Code-Switch Aware:** Flags uncertain/mixed-language inputs using probability thresholds.
* **Hardware Tested:** Built and benchmarked on an Intel Core i3 with 8GB RAM.

## Quick Start

```bash
git clone https://github.com/davisville/tekyerema.git
cd tekyerema
uv sync
```

## Commands

All commands run via `uv run` using entry points defined in `pyproject.toml`.

### Train & Export the INT8 ONNX Model

```bash
uv run train
```

This downloads the FLORES-200 dataset (~25MB), trains a TF-IDF + SGD pipeline, exports to ONNX (opset 15), and applies dynamic INT8 quantization. Outputs:
- `models/ghana_lang_router_fp32.onnx` — full-precision model
- `models/ghana_lang_router_int8.onnx` — quantized model (~2 MB)
- `models/vocab.json` — vocabulary + IDF for zero-dependency inference

### Benchmark / Classify Text

```bash
# Run default language samples
uv run benchmark

# Classify custom text
uv run benchmark "How are you"

# Multiple texts
uv run benchmark "Me ma wo akye" "Good morning" "Ina kwana"

# Options
uv run benchmark --model models/ghana_lang_router_int8.onnx --warmup 5 "Test text"
```

| Option | Description |
|--------|-------------|
| `texts` (positional) | Text samples to classify; if omitted, runs built-in defaults |
| `-m`, `--model` | Path to quantized ONNX model (default: `models/ghana_lang_router_int8.onnx`) |
| `-w`, `--warmup` | Warmup runs before timing (default: `2`) |

### Output Format

```
Input Phrase                               | Pred     | Conf   | Latency   | Status
--------------------------------------------------------------------------------------------
How are you                                | English  | 93.4% |   0.62 ms | CONFIDENT
```

- **Pred** — Predicted language name
- **Conf** — Maximum softmax probability
- **Latency** — End-to-end inference time (preprocessing + ONNX runtime)
- **Status** — `CONFIDENT` if confidence ≥ 65%, else `UNCERTAIN / CODE-SWITCH`

## Project Structure

```text
tekyerema/
├── docs/                       # Documentation (architecture, config, training, env)
│   ├── architecture/           # System design, data flow, components
│   ├── config/                 # Configuration module docs
│   ├── training/               # Pipeline, dataset, export, benchmark
│   └── env/                    # Setup, uv guide, dependencies
├── models/                     # Exported ONNX models & vocab
│   ├── ghana_lang_router_int8.onnx
│   └── vocab.json
├── src/tekyerema/              # Source package
│   ├── __init__.py             # Package entry point
│   ├── config.py               # Typed dataclass configuration
│   ├── data.py                 # Dataset download, cleaning, augmentation
│   ├── model.py                # Pipeline construction & training
│   ├── export.py               # ONNX conversion & INT8 quantization
│   ├── train.py                # Training orchestration entrypoint
│   └── benchmark.py            # Benchmark & inference CLI
├── pyproject.toml              # Project config (deps, scripts, build)
├── uv.lock                     # Locked dependency graph
└── README.md
```

## Configuration

All hyperparameters live in `src/tekyerema/config.py` as frozen dataclasses:

| Config | Purpose |
|--------|---------|
| `DataConfig` | Dataset URL, splits, train ratio |
| `LangConfig` | Language codes & names (6 Ghanaian languages) |
| `VectorizerConfig` | TF-IDF: `char_wb`, ngram 2–4, 35k features |
| `ClassifierConfig` | SGD: `log_loss`, α=1e-5, 1000 iters |
| `ONNXConfig` | Opset 15, no zipmap |
| `QuantizationConfig` | Dynamic INT8 (`QInt8`) |
| `PathConfig` | Output directories & filenames |

Override at runtime:
```python
from tekyerema.config import Config, VectorizerConfig

custom = Config(vectorizer=VectorizerConfig(max_features=50000))
```

## Model Details

| Property | Value |
|----------|-------|
| **Architecture** | TF-IDF (`char_wb`, 2–4 grams) + SGD (logistic, L2) |
| **Languages** | Twi, Ewe, Ga, Dagbani, Hausa, English |
| **FP32 Size** | ~5–8 MB |
| **INT8 Size** | ~1–2 MB |
| **Inference Latency** | 0.2–0.6 ms (single-threaded CPU) |
| **Opset** | 15 |
| **Quantization** | Dynamic weight-only INT8 |

## Data & License

Trained on open-source parallel sentences from Meta's [FLORES-200](https://github.com/facebookresearch/flores) dataset (CC-BY-SA 4.0). Released under an open-source license for public digital infrastructure.

## Documentation

- **Architecture**: [`docs/architecture/`](docs/architecture/) — system design, data flow, component diagram
- **Configuration**: [`docs/config/`](docs/config/) — config module, dataclass reference, customization
- **Training**: [`docs/training/`](docs/training/) — pipeline, dataset, ONNX export, benchmark CLI
- **Environment**: [`docs/env/`](docs/env/) — setup, uv guide, dependencies