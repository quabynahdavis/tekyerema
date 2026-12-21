# Setup and Environment Guide

## Prerequisites

- Python >= 3.12
- [uv](https://github.com/astral-sh/uv) (Extremely fast Python package installer and resolver)

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/quabynahdavis/tekyerema.git
cd tekyerema
```

### 2. Install dependencies with `uv`
```bash
uv sync
```

This automatically creates a `.venv` virtual environment if one does not exist and installs all required dependencies specified in `pyproject.toml`.

## Environment Verification

Verify that all dependencies and entry points are functioning properly:

```bash
uv run python -c "import numpy; import sklearn; import onnxruntime; import skl2onnx; print('All modules loaded successfully!')"
```

## Running Project Commands

The project defines entry points in `pyproject.toml`. You can invoke them using `uv run`:

```bash
# Run main entrypoint
uv run tekyerema

# Run training pipeline
uv run train

# Run benchmark script (default samples)
uv run benchmark

# Run benchmark with custom text
uv run benchmark "How are you"

# Run benchmark with multiple texts
uv run benchmark "Me ma wo akye" "Good morning"
```
