# Training Pipeline Overview

## Purpose

The training pipeline (`src/tekyerema/train.py`) builds a multilingual language identification model for 6 Ghanaian languages using scikit-learn, exports to ONNX, and applies dynamic quantization for deployment.

## Pipeline Architecture

```
FLORES-200 Dataset
       │
       ▼
┌──────────────────┐
│  Download &      │
│  Extract         │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Load & Clean    │
│  Text (per lang) │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Chunk & Augment │
│  (prefix/suffix) │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Train/Test Split│
│  (85/15 per lang)│
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  TF-IDF Vectorizer│
│  (char_wb, 2-4)  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  SGD Classifier  │
│  (log_loss, L2)  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Evaluate        │
│  (classification │
│   report)        │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Export to ONNX  │
│  (opset 15)      │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Quantize (INT8) │
│  Dynamic         │
└──────────────────┘
```

## Key Components

### 1. Data Loading (`load_data`)

- Downloads FLORES-200 dataset (~25MB) from Meta AI
- Extracts `dev` and `devtest` splits for each language
- Cleans text: removes URLs, normalizes whitespace, lowercases
- Augments by adding 4-word prefixes/suffixes for short texts

### 2. Text Preprocessing (`clean_text`)

```python
def clean_text(text):
    text = re.sub(r"http\S+|www\.\S+", "", text)  # Remove URLs
    text = re.sub(r"\s+", " ", text).strip().lower()  # Normalize
    return text
```

### 3. Data Augmentation

For each text with ≥6 words, creates:
- Full text
- First 4 words (prefix)
- Last 4 words (suffix)

This increases training samples and improves robustness to short queries.

### 4. Train/Test Split

Per-language stratified split (85% train, 15% test) to maintain class balance.

### 5. TF-IDF Vectorizer

```python
TfidfVectorizer(
    analyzer="char_wb",      # Character n-grams with word boundaries
    ngram_range=(2, 4),      # 2-4 character n-grams
    max_features=35000,      # Vocabulary limit
    sublinear_tf=True,       # log(1 + tf) scaling
    dtype=np.float32         # ONNX-compatible dtype
)
```

**Why char_wb?** Works well for language ID - captures character patterns unique to each language without needing word segmentation.

### 6. SGD Classifier

```python
SGDClassifier(
    loss="log_loss",         # Logistic regression
    alpha=1e-5,              # L2 regularization
    max_iter=1000,           # Convergence iterations
    random_state=42          # Reproducibility
)
```

**Why SGD?** Fast, scalable, works well with sparse TF-IDF features, supports online learning.

### 7. Evaluation

Prints classification report with precision, recall, F1-score per language.

### 8. ONNX Export

```python
initial_type = [("input", StringTensorType([None, 1]))]
onnx_model = convert_sklearn(
    pipeline,
    initial_types=initial_type,
    target_opset=15,
    options={id(pipeline): {"zipmap": False}}
)
```

- Input: String tensor `[batch_size, 1]`
- Output: Class probabilities (zipmap disabled for simpler output)
- Opset 15 for broad compatibility

### 9. Dynamic Quantization

```python
quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
```

- Quantizes weights to INT8 at runtime
- Reduces model size ~4x with minimal accuracy loss
- No calibration data needed

## Outputs

| File | Description | Size |
|------|-------------|------|
| `models/ghana_lang_router_fp32.onnx` | Full precision model | ~2-5 MB |
| `models/ghana_lang_router_int8.onnx` | Quantized model | ~0.5-1.5 MB |

## Running Training

```bash
# Using uv (recommended)
uv run python -m tekyerema.train

# Or with train script entry point
uv run train
```

## Expected Output

```
Downloading FLORES-200 dataset (~25MB)...
Extracting dataset...
Loading & cleaning Ghanaian language text...
Training multilingual router on CPU...

--- Evaluation Report ---
              precision    recall  f1-score   support

         Twi       0.98      0.97      0.98      1234
         Ewe       0.96      0.95      0.95      1156
           Ga       0.97      0.98      0.97      1089
      Dagbani       0.95      0.94      0.94       967
       Hausa       0.99      0.99      0.99      1456
      English       0.99      0.99      0.99      1567

    accuracy                           0.97      7469
   macro avg       0.97      0.97      0.97      7469
weighted avg       0.97      0.97      0.97      7469

SUCCESS! Saved models/ghana_lang_router_int8.onnx (0.85 MB)
```

## Configuration

All parameters now configurable via `tekyerema.config`:

```python
from tekyerema.config import config

# Access any parameter
config.data.train_split_ratio    # 0.85
config.vectorizer.max_features   # 35000
config.classifier.alpha          # 1e-5
config.paths.int8_path           # models/ghana_lang_router_int8.onnx
```

See [Config Documentation](../config/01-config-module.md) for full reference.