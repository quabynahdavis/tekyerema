# Tekyerema Documentation

## Overview

Documentation for the Tekyerema project - a Ghanaian language identification model using scikit-learn, ONNX, and quantization.

## Domain Index

| Domain | Directory | Description |
|--------|-----------|-------------|
| Architecture | [`architecture/`](architecture/) | System design, component relationships, data flow |
| Configuration | [`config/`](config/) | Configuration module documentation |
| Training | [`training/`](training/) | Training pipeline, dataset, model export |
| Environment | [`env/`](env/) | Setup, dependencies, uv, virtual environments |

## Project Structure

```
tekyerema/
├── docs/
│   ├── architecture/
│   ├── config/
│   ├── training/
│   └── env/
├── src/tekyerema/
│   ├── __init__.py
│   ├── config.py
│   ├── train.py
│   └── benchmark.py
├── pyproject.toml
├── uv.lock
└── README.md