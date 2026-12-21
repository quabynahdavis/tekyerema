# Tɛkyerɛma

Offline, sub-millisecond language identification for **7 Ghanaian and West African languages** (`Twi`, `Ewe`, `Ga`, `Dagbani`, `Hausa`, `English`, and `Ghanaian Pidgin`). Packaged as a compact **1.74 MB ONNX** model + **2.12 MB** character n-gram vocabulary for edge and low-resource CPUs.

## Why Tɛkyerɛma?

* **Zero Cloud / Zero Data:** Runs 100% locally via ONNX Runtime on standard consumer hardware.
* **Lightweight Pure-NumPy + ONNX Pipeline:** Character n-gram TF-IDF vectorization (`char_wb`, 2–5 grams) paired with a linear logistic classifier exported to ONNX opset 15.
* **Orthography & Code-Switch Aware:** Normalizes open vowels (`ɛ → e`, `ɔ → o`) so ASCII-typed messages match formal orthography, and flags low-confidence or mixed-language inputs (`UNCERTAIN / CODE-SWITCH`).
* **Hardware Validated:** Trained and benchmarked on an Intel Core i3 laptop with 8 GB RAM (~0.34–0.68 ms per query).

## Quick Start

```bash
git clone https://github.com/quabynahdavis/tekyerema.git
cd tekyerema
uv sync

```

## Commands

All commands run via `uv run` using entry points defined in `pyproject.toml`.

### Train & Export the Model

```bash
uv run train

```

Downloads FLORES-200 (~25 MB) if not cached, loads balanced local corpora (`data/ga.txt`, `data/dagbani.txt`, `data/pidgin.txt`), trains the TF-IDF + SGD pipeline, prints a 7-class evaluation report, and exports:

* `models/ghana_lang_router_int8.onnx` — serialized ONNX classifier (`1.74 MB`)
* `models/vocab.json` — character n-gram vocabulary and IDF weights (`2.12 MB`)

### Benchmark & Classify Text

```bash
# Run built-in 7-language benchmark suite
uv run benchmark

# Classify custom text
uv run benchmark "Abeg send me the momo number now"

# Classify multiple phrases
uv run benchmark "Me ma wo akye" "Ojekoo, te oyɔɔ tɛŋŋ?" "Ina kwana"

# Custom model path or warmup runs
uv run benchmark --model models/ghana_lang_router_int8.onnx --warmup 5 "Test text"

```

## Core i3 Benchmark Results (v0.1.0)

Evaluated on an Intel Core i3 CPU (single-threaded `CPUExecutionProvider`):

| Input Phrase | Pred | Conf | Latency | Status |
| --- | --- | --- | --- | --- |
| `Me ma wo akye, wo ho te sen?` | Twi | 87.6% | 0.68 ms | CONFIDENT |
| `Mema wo akye, wo ho te sɛn?` | Twi | 94.0% | 0.48 ms | CONFIDENT |
| `Ŋdi, aleke nèle?` | Ewe | 80.6% | 0.38 ms | CONFIDENT |
| `Ojekoo, te oyɔɔ tɛŋŋ?` | Ga | 65.6% | 0.34 ms | CONFIDENT |
| `Dasuba, wula ka a be?` | Dagbani | 44.7% | 0.39 ms | UNCERTAIN / CODE-SWITCH |
| `Ina kwana, yaya aiki?` | Hausa | 94.2% | 0.41 ms | CONFIDENT |
| `Good morning, how is work going today?` | English | 64.9% | 0.37 ms | UNCERTAIN / CODE-SWITCH |
| `Abeg send me the momo number now` | Pidgin | 92.8% | 0.36 ms | CONFIDENT |
| `Chale please send the file before 5pm` | Pidgin | 83.2% | 0.34 ms | CONFIDENT |

### Held-Out Test Set Performance (4,960 Samples)

* **Macro F1-Score:** `0.99` (`0.98–0.99` across all 7 languages)
* **Overall Accuracy:** `0.99`

## Known Limitations & Roadmap (v0.1.0 → v0.2.0)

* **Domain Shift in Dagbani & Ga:** Because open Dagbani and Ga text corpora skew toward navigation directions, news articles, and religious texts, short conversational greetings (e.g., *"Dasuba, wula ka a be?"*) exhibit lower confidence than formal or spatial sentences. Expanding native-speaker conversational corpora is the top priority for v0.2.0.
* **In-the-Wild Evaluation:** v0.1.0 is validated on held-out benchmark splits and curated prompts; real-world evaluation on noisy WhatsApp/SMS transcripts and social media code-switching is planned next.

## Project Structure

```text
tekyerema/
├── data/                       # Local balanced corpora (ga.txt, dagbani.txt, pidgin.txt)
├── docs/en/                    # English documentation root (OVERVIEW.md, CHANGELOG.md)
│   ├── architecture/           # System design, data flow, component diagram
│   ├── config/                 # Configuration module and dataclass reference
│   ├── env/                    # Setup, uv workflow, and dependencies
│   └── training/               # Training pipeline, dataset, export, benchmark, roadmap
├── models/                     # Exported ONNX classifier & vocab.json
├── src/tekyerema/              # Source package
│   ├── __init__.py             # Package entry point
│   ├── config.py               # Typed dataclass configuration
│   ├── data.py                 # Dataset download, cleaning, vowel normalization, augmentation
│   ├── model.py                # TF-IDF + SGD pipeline construction & training
│   ├── export.py               # ONNX classifier & vocab.json export
│   ├── train.py                # Training orchestration entrypoint
│   └── benchmark.py            # Pure-NumPy vectorizer + ONNX Runtime CLI
├── LICENSE                     # Dual license (MIT code / CC BY-NC-SA 4.0 data & weights)
├── NOTICE.md                   # Upstream dataset attribution & provenance
├── pyproject.toml              # Project metadata, dependencies, CLI scripts
└── README.md

```

## Licensing & Attribution

* **Source Code:** Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
* **Datasets & Pre-Trained Weights:** Built using Meta AI's **FLORES-200** (`CC BY-SA 4.0`) and **Ghana NLP / Ghana NLP Community** corpora (`CC BY-NC 4.0`), plus community-contributed Ghanaian Pidgin and conversational seed phrases. Pre-trained weights and bundled corpora are for **non-commercial research and public-interest use** under `CC BY-NC-SA 4.0`. See [`NOTICE.md`](NOTICE.md) for full citations.

## Documentation

* **Documentation Index:** [`docs/en/OVERVIEW.md`](docs/en/OVERVIEW.md)
* **Architecture:** [`docs/en/architecture/`](docs/en/architecture/)
* **Configuration:** [`docs/en/config/`](docs/en/config/)
* **Training & Benchmark:** [`docs/en/training/`](docs/en/training/)
* **Environment:** [`docs/en/env/`](docs/en/env/)
