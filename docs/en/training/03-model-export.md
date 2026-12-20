# ONNX Export & Runtime Artifacts

## Export Architecture

`src/tekyerema/export.py` serializes the pipeline into two lightweight files:

1. **`models/vocab.json` (`2.12 MB`):** Stores `ngram_range` (`[2, 5]`), `sublinear_tf`, the 65,000-entry character n-gram vocabulary map, and `float32` IDF weights.
2. **`models/ghana_lang_router_int8.onnx` (`1.74 MB`):** Converts the trained multi-class `SGDClassifier` to ONNX opset 15 (`zipmap=False`) accepting `float32[batch, 65000]` feature vectors and outputting predicted labels + class probabilities.

## Inference Without Scikit-Learn

`CharWbVectorizer` in `src/tekyerema/benchmark.py` reproduces scikit-learn's `char_wb` sublinear TF-IDF + L2 normalization in pure NumPy, meaning deployment requires only `numpy` and `onnxruntime`.
