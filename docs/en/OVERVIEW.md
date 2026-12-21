# Tekyerema Documentation

## Overview

Technical documentation for **Tɛkyerɛma** — an offline, sub-millisecond language identification system for 7 Ghanaian and West African languages (`Twi`, `Ewe`, `Ga`, `Dagbani`, `Hausa`, `English`, and `Ghanaian Pidgin`).

Current release: **v0.1.0**

This directory is the English (`en`) language root for all project documentation. Documentation is grouped by domain, with one folder per domain holding sequentially numbered topic files. Domain scope and the complete file index are consolidated below; the project and documentation revision history lives in [`CHANGELOG.md`](CHANGELOG.md).

## Domain Scope

| Domain | Directory | Files | Description |
| --- | --- | --- | --- |
| Architecture | [`architecture/`](architecture/) | 3 | System design, inference flow, module dependencies |
| Configuration | [`config/`](config/) | 3 | Typed dataclass configuration reference |
| Training | [`training/`](training/) | 5 | Hybrid dataset pipeline, ONNX export, benchmark CLI, v0.2.0 roadmap |
| Environment | [`env/`](env/) | 3 | Setup, dependencies, `uv` workflow |

## Complete File Index

### Architecture

System architecture documentation for the Tekyerema language identification project.

| File | Description |
| --- | --- |
| [`01-system-design.md`](architecture/01-system-design.md) | High-level system architecture, key modules, and design decisions |
| [`02-data-flow.md`](architecture/02-data-flow.md) | Data flow from dataset to deployed model, plus the runtime inference flow |
| [`03-component-diagram.md`](architecture/03-component-diagram.md) | Component relationships, module responsibilities, and interfaces |

### Configuration

Documentation for the Tekyerema configuration module (`src/tekyerema/config.py`).

| File | Description |
| --- | --- |
| [`01-config-module.md`](config/01-config-module.md) | Config module overview and usage |
| [`02-dataclass-reference.md`](config/02-dataclass-reference.md) | Complete dataclass reference |
| [`03-customization.md`](config/03-customization.md) | How to customize configuration at runtime |

### Training

Documentation for the Tekyerema training pipeline and benchmark utilities.

| File | Description |
| --- | --- |
| [`01-training-pipeline.md`](training/01-training-pipeline.md) | Training pipeline overview and the v0.1.0 held-out evaluation report |
| [`02-dataset.md`](training/02-dataset.md) | FLORES-200 and local corpora details, licensing, and preprocessing |
| [`03-model-export.md`](training/03-model-export.md) | ONNX export, INT8 dynamic quantization, and runtime artifacts |
| [`04-benchmark.md`](training/04-benchmark.md) | Benchmark CLI usage and evaluation methodology |
| [`05-roadmap.md`](training/05-roadmap.md) | v0.2.0 roadmap: Dagbani/Ga domain shift, real code-switch detection, in-the-wild evaluation, acceptance criteria |

### Environment

Documentation for the Tekyerema development environment setup.

| File | Description |
| --- | --- |
| [`01-setup.md`](env/01-setup.md) | Project setup and installation |
| [`02-uv-guide.md`](env/02-uv-guide.md) | `uv` package manager usage |
| [`03-dependencies.md`](env/03-dependencies.md) | Dependency reference and graph |

## Related Documents

* [`CHANGELOG.md`](CHANGELOG.md) — project and documentation revision history
* [`README.md`](../../README.md) — project overview, quick start, and benchmark results
* [`NOTICE.md`](../../NOTICE.md) — upstream dataset attribution and provenance
* [`LICENSE`](../../LICENSE) — dual license terms
