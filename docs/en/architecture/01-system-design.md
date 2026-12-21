# System Architecture

## Overview

Tɛkyerɛma is a low-latency, lightweight language identification engine built for Ghanaian and West African languages. It classifies text strings into one of **7 language categories** (`Twi`, `Ewe`, `Ga`, `Dagbani`, `Hausa`, `English`, `Pidgin`) in under 1 ms on consumer CPUs.

## Architectural Layers

```
┌────────────────────────────────────────────────────────┐
│                   Consumer Layer                       │
│     (CLI / Offline Edge / ASR & Translation Router)    │
└───────────────────────────┬────────────────────────────┘
                            │ Raw Text
                            ▼
┌────────────────────────────────────────────────────────┐
│              Preprocessing & Vectorization             │
│   clean_text() (ɛ→e, ɔ→o) + CharWbVectorizer (NumPy)   │
│         char_wb n-grams (2–5), 65,000 features         │
└───────────────────────────┬────────────────────────────┘
                            │ float32[1, 65000]
                            ▼
┌────────────────────────────────────────────────────────┐
│               ONNX Runtime Classifier                  │
│      models/ghana_lang_router_int8.onnx (opset 15)     │
│        Multi-Class Logistic SGD (7 languages)          │
└───────────────────────────┬────────────────────────────┘
                            │ Predicted Label + Probabilities
                            ▼
┌────────────────────────────────────────────────────────┐
│             Confidence & Code-Switch Gate              │
│       conf >= 0.65 → CONFIDENT | else → UNCERTAIN      │
└────────────────────────────────────────────────────────┘

```

## Key Modules

1. **[`config.py`](../../../src/tekyerema/config.py):** Frozen dataclasses defining dataset sources, 7-language mappings, n-gram bounds `(2, 5)`, `max_features=65000`, and artifact paths.
2. **[`data.py`](../../../src/tekyerema/data.py):** Downloads FLORES-200, loads balanced local corpora (`data/ga.txt`, `data/dagbani.txt`, `data/pidgin.txt`), normalizes open vowels, and generates 4-word prefix/suffix chunks.
3. **[`model.py`](../../../src/tekyerema/model.py):** Constructs and fits the scikit-learn `TfidfVectorizer` + `SGDClassifier` pipeline.
4. **[`export.py`](../../../src/tekyerema/export.py):** Exports the vectorizer vocabulary/IDF weights to `models/vocab.json` and converts the linear classifier to `models/ghana_lang_router_int8.onnx`.
5. **[`train.py`](../../../src/tekyerema/train.py):** End-to-end training, evaluation, and artifact export entrypoint.
6. **[`benchmark.py`](../../../src/tekyerema/benchmark.py):** Zero-scikit-learn-dependency runtime using `CharWbVectorizer` (pure NumPy) + `onnxruntime` for sub-millisecond CPU inference.

## Design Decisions

* **Character N-Grams with Word Boundaries (`char_wb`, 2–5):** Captures affixation, digraphs (`gb`, `kp`, `ny`, `sh`), and special characters (`ŋ`, `ɣ`) across Kwa, Gur, Chadic, and Creole languages without needing language-specific word tokenizers.
* **Open-Vowel Normalization (`ɛ → e`, `ɔ → o`):** Ensures users typing informal ASCII on standard mobile keyboards match formal orthographic training text.
* **Split Vectorizer + ONNX Classifier:** Exporting `vocab.json` (`2.12 MB`) alongside the ONNX linear model (`1.74 MB`) avoids slow custom string-op overhead in ONNX while keeping runtime dependencies minimal (`numpy` + `onnxruntime`).
