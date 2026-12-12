# Benchmark & Evaluation

## Overview

The `benchmark.py` module provides command-line interface for evaluating the Tekyerema language identification model on custom text inputs or default samples.

## Quick Start

```bash
# Run with default samples
uv run benchmark

# Classify custom text
uv run benchmark "How are you"

# Multiple texts
uv run benchmark "Me ma wo akye" "Good morning" "Ina kwana"

# With options
uv run benchmark --model models/ghana_lang_router_int8.onnx --warmup 5 "Test text"
```

## Command-Line Interface

### Positional Arguments

| Argument | Type | Description |
|----------|------|-------------|
| `texts` | `str...` | One or more text samples to classify. If omitted, runs built-in default samples. |

### Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m`, `--model` | `Path` | `models/ghana_lang_router_int8.onnx` | Path to quantized ONNX model |
| `-w`, `--warmup` | `int` | `2` | Number of warmup inference runs before timing |
| `-h`, `--help` | | | Show help message |

## Examples

### Default Samples

```bash
$ uv run benchmark
Input Phrase                               | Pred     | Conf   | Latency   | Status
--------------------------------------------------------------------------------------------
Me ma wo akye, wo ho te sen?               | Twi      | 94.2% |   0.45 ms | CONFIDENT
Ŋdi, aleke nèle?                           | Ewe      | 87.1% |   0.38 ms | CONFIDENT
Ina kwana, yaya aiki?                      | Hausa    | 98.3% |   0.22 ms | CONFIDENT
Good morning, how is work going today?     | English  | 97.8% |   0.25 ms | CONFIDENT
Abeg send me the momo number now           | English  | 92.1% |   0.23 ms | CONFIDENT
```

### Custom Text

```bash
$ uv run benchmark "How are you"
Input Phrase                               | Pred     | Conf   | Latency   | Status
--------------------------------------------------------------------------------------------
How are you                                | English  | 93.4% |   0.62 ms | CONFIDENT
```

### Multiple Texts

```bash
$ uv run benchmark "Me ma wo akye" "Ina kwana" "Hello world"
Input Phrase                               | Pred     | Conf   | Latency   | Status
--------------------------------------------------------------------------------------------
Me ma wo akye                              | Twi      | 91.2% |   0.41 ms | CONFIDENT
Ina kwana                                  | Hausa    | 96.8% |   0.24 ms | CONFIDENT
Hello world                                | English  | 94.5% |   0.28 ms | CONFIDENT
```

### Custom Model Path

```bash
$ uv run benchmark --model ./models/custom_int8.onnx "Test text"
```

### Adjust Warmup Runs

```bash
$ uv run benchmark --warmup 10 "Test text"
```

## Output Format

| Column | Description |
|--------|-------------|
| `Input Phrase` | Original text (truncated to 42 chars) |
| `Pred` | Predicted language name |
| `Conf` | Maximum softmax probability |
| `Latency` | End-to-end inference time in milliseconds |
| `Status` | `CONFIDENT` if confidence ≥ 65%, else `UNCERTAIN / CODE-SWITCH` |

## Confidence Threshold

The confidence threshold (default 0.65) can be modified in the source code:

```python
# In benchmark.py
status = "CONFIDENT" if conf >= 0.65 else "UNCERTAIN / CODE-SWITCH"
```

Lower the threshold for more permissive classification, raise it for stricter filtering.

## Programmatic Usage

```python
from tekyerema.benchmark import main, load_session, run_inference, format_results
from pathlib import Path

# Custom model
session, vectorizer = load_session(Path("models/ghana_lang_router_int8.onnx"))

# Run inference
texts = ["Me ma wo akye", "How are you"]
results = run_inference(session, vectorizer, texts)

# Print results
format_results(results, texts)
```

## Python Module Invocation

```bash
# Equivalent to uv run benchmark
uv run python -m tekyerema.benchmark "Custom text"
```

## Default Samples

When no arguments provided, the following language-representative samples are evaluated:

1. **Twi**: `"Me ma wo akye, wo ho te sen?"`
2. **Ewe**: `"Ŋdi, aleke nèle?"`
3. **Hausa**: `"Ina kwana, yaya aiki?"`
4. **English**: `"Good morning, how is work going today?"`
5. **Code-switched**: `"Abeg send me the momo number now"`

Note: Ga and Dagbani samples were omitted from defaults due to dataset availability.

## Performance Notes

- Latency includes text preprocessing (character n-gram extraction) + ONNX inference
- Typical single-threaded CPU latency: **0.2–0.6 ms**
- Warmup runs (default 2) ensure JIT compilation is complete before timing
- INT8 quantization provides ~4x speedup over FP32 with minimal accuracy loss