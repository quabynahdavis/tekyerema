# ONNX Export & Quantization

## Overview

This guide covers exporting the trained scikit-learn model to ONNX format and applying dynamic quantization for optimized inference.

## ONNX Export

### Why ONNX?

ONNX (Open Neural Network Exchange) provides:
- **Interoperability** - Run inference in Python, C++, Java, Node.js, etc.
- **Performance** - Optimized runtimes (ONNX Runtime) are highly efficient
- **Deployment** - Standard format for model serving

### Export Process

```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType

# Define input type for TF-IDF + Classifier pipeline
initial_type = [("input", StringTensorType([None, 1]))]

# Convert sklearn pipeline to ONNX
onnx_model = convert_sklearn(
    pipeline,
    initial_types=initial_type,
    target_opset=15,        # ONNX opset version
    options={id(pipeline): {"zipmap": False}}  # Disable zipmap output
)

# Save the model
with open(fp32_path, "wb") as f:
    f.write(onnx_model.SerializeToString())
```

### Input/Output Format

**Input:**
- Type: `string` tensor
- Shape: `[batch_size, 1]`
- Preprocessing: Text must be cleaned (URL removed, lowercase, whitespace normalized)

**Output:**
- Type: `float32` tensor of shape `[batch_size, num_classes]`
- Values: Class probabilities (softmax)
- Classes: `["Twi", "Ewe", "Ga", "Dagbani", "Hausa", "English"]`

### ONNX Opset 15

Using opset 15 for:
- Better string handling
- Improved performance
- Broader runtime compatibility

## Dynamic Quantization

### Why Quantize?

Quantization converts FP32 weights to INT8:
- **Size reduction**: ~4x smaller models
- **Memory**: Lower RAM usage during inference
- **Speed**: Faster inference on CPU with AVX2/AVX512
- **Power**: Lower energy consumption (important for mobile/edge)

### Dynamic vs Static Quantization

| Type | When applied | Calibration needed | Size reduction |
|------|--------------|-------------------|----------------|
| Dynamic | At runtime | No | ~4x |
| Static | During export | Yes | ~4x |

We use **dynamic quantization** because:
- No calibration dataset required
- Simpler workflow
- Good enough accuracy for this task (~0.5% F1 drop typically)

### Quantization Code

```python
from onnxruntime.quantization import QuantType, quantize_dynamic

quantize_dynamic(
    model_input=fp32_path,          # Input: FP32 model
    model_output=int8_path,         # Output: INT8 model
    weight_type=QuantType.QInt8     # Quantize weights to INT8
)
```

### Quantization Config

```python
@dataclass(frozen=True)
class QuantizationConfig:
    weight_type: str = "QInt8"  # Options: QInt8, QUInt8
```

## Model Files

| File | Precision | Size | Use Case |
|------|-----------|------|----------|
| `ghana_lang_router_fp32.onnx` | FP32 | ~2-5 MB | Accuracy-critical, CPU with AVX |
| `ghana_lang_router_int8.onnx` | INT8 | ~0.5-1.5 MB | General deployment, mobile, edge |

## Inference

### Using ONNX Runtime (Python)

```python
import numpy as np
import onnxruntime as ort
from tekyerema.config import config

# Load model
session = ort.InferenceSession(str(config.paths.int8_path))

# Preprocess input
texts = ["Meda wo akyɛ wo", "This is English"]

# Run inference
outputs = session.run(None, {"input": np.array(texts).reshape(-1, 1)})
probabilities = outputs[0]

# Get predictions
predictions = np.argmax(probabilities, axis=1)
```

### Using ONNX Runtime (Node.js)

```javascript
const ort = require('onnxruntime-node');
const session = await ort.InferenceSession.create('models/ghana_lang_router_int8.onnx');

const input = new ort.Tensor('string', ['Meda wo akyɛ wo'], [1, 1]);
const results = await session.run({ input });
```

### Using ONNX Runtime (C++)

See [ONNX Runtime C++ API](https://onnxruntime.ai/docs/api/cpp/) documentation for C++ inference.

## Verifying Accuracy After Quantization

```python
from onnxruntime import InferenceSession
import numpy as np

# Load quantized model
session = InferenceSession(str(config.paths.int8_path))

# Test with known texts
test_texts = np.array([["Meda wo akyɛ wo"], ["Hello world"]]).reshape(-1, 1)
outputs = session.run(None, {"input": test_texts})

# Compare with sklearn pipeline
sklearn_preds = pipeline.predict(["Meda wo akyɛ wo"])
onnx_preds = np.argmax(outputs[0], axis=1)
```

## Model Metadata

ONNX models can include metadata:

```python
# Add metadata (optional)
onnx_model.metadata_props.add(key="author", value="Tekyerema")
onnx_model.metadata_props.add(key="languages", value="tw,ee,gaa,dag,ha,en")
onnx_model.metadata_props.add(key="version", value="0.1.0")
```

## Performance Tips

1. **Use INT8 for deployment** - 4x smaller, nearly same accuracy
2. **Batch inputs** - Process multiple texts at once for throughput
3. **Cache session** - Create `InferenceSession` once, reuse
4. **Warm-up** - Run a few dummy inferences to warm up JIT compilation

## Troubleshooting

### Error: `Invalid input shape`

Ensure input is `[batch_size, 1]` string tensor:
```python
# Correct
input = np.array(["text1", "text2"]).reshape(-1, 1)

# Wrong - missing reshape
input = np.array(["text1", "text2"])
```

### Error: `Model input type mismatch`

FP32 model needs `float32` output comparison; INT8 model outputs `float32` probabilities.

### Accuracy drop after quantization

- Try `QuantType.QUInt8` for unsigned integers
- Consider training with more data or different architecture
- Verify preprocessing is identical between sklearn and ONNX