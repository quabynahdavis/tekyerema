# Data Flow

## End-to-End Training Flow

```
┌──────────────────┐
│   FLORES-200     │  Download (~25 MB tar.gz)
│   (Meta AI)      │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Extract to      │  flores200_dataset/
│  local disk      │    dev/ + devtest/
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Per-language    │  For each of 6 langs:
│  file iteration  │    read dev + devtest
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  clean_text()    │  • strip URLs
│                  │  • collapse whitespace
│                  │  • lower-case
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Chunk / Augment │  • keep full sentence
│                  │  • add 4-word prefix
│                  │  • add 4-word suffix
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  85/15 Split     │  Per-language stratified
│  (per lang)      │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  TF-IDF Vectorizer│  char_wb 2-4 grams
│  fit_transform   │  max 35k features
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  SGDClassifier   │  log_loss + L2
│  fit()           │  α=1e-5, 1000 iters
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Evaluation      │  classification_report
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  convert_sklearn │  skl2onnx → ONNX opset 15
│  (full pipeline) │  StringTensorType input
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Save FP32       │  ghana_lang_router_fp32.onnx
│  .onnx file      │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  quantize_dynamic│  Weight-only INT8
│  (ONNX Runtime)  │  QInt8
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Save INT8       │  ghana_lang_router_int8.onnx
│  .onnx file      │  (target artifact)
└──────────────────┘
```

## Inference Flow (Runtime)

```
Raw text string
      │
      ▼
┌──────────────────┐
│  Pre-process     │  Same clean_text()
│  (client-side)   │
└────────┬─────────┘
      │
      ▼
┌──────────────────┐
│  ONNX Session    │  ort.InferenceSession
│  (int8 model)    │  ("models/ghana_lang_router_int8.onnx")
└────────┬─────────┘
      │
      ▼
┌──────────────────┐
│  session.run()   │  Input: string[batch,1]
│                  │  Output: float32[batch,6]
└────────┬─────────┘
      │
      ▼
┌──────────────────┐
│  Post-process    │  argmax → language tag
│                  │  scores → confidence
└────────┬─────────┘
      │
      ▼
Language prediction + confidence
```

## Data Shapes

| Stage | Shape / Type | Description |
|-------|--------------|-------------|
| Raw dataset lines | `list[str]` | ~1-2K per language per split |
| Cleaned texts | `list[str]` | After URL removal, lowercase |
| Augmented chunks | `list[str]` | 2-3× original (prefix/suffix) |
| Train split X | `list[str]` | 85% per language |
| Train split y | `list[str]` | Language names |
| TF-IDF matrix | `csr_matrix[n, 35000]` | Sparse float32 |
| ONNX input | `string[batch, 1]` | Batch of single texts |
| ONNX output | `float32[batch, 6]` | Probabilities per class |
| Final pred | `int[batch]` | argmax indices 0-5 |