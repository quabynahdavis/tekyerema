# Configuration Customization

## Overview

This guide shows how to customize the Tekyerema configuration for different experiments, languages, or deployment scenarios.

## Creating Custom Configurations

### Override Single Values

```python
from tekyerema.config import Config, VectorizerConfig

# Change vocabulary size only
config = Config(
    vectorizer=VectorizerConfig(max_features=50000)
)
```

### Override Multiple Sections

```python
from tekyerema.config import (
    Config, DataConfig, LangConfig,
    VectorizerConfig, ClassifierConfig,
    ONNXConfig, QuantizationConfig, PathConfig
)

config = Config(
    data=DataConfig(train_split_ratio=0.9),
    langs=LangConfig(langs={
        "twi_Latn": "Twi",
        "ewe_Latn": "Ewe",
        "eng_Latn": "English",
    }),
    vectorizer=VectorizerConfig(
        ngram_range=(3, 5),
        max_features=50000,
    ),
    classifier=ClassifierConfig(
        alpha=1e-4,
        max_iter=2000,
    ),
    paths=PathConfig(
        models_dir="models/experiment_1",
        fp32_model_name="router_fp32.onnx",
        int8_model_name="router_int8.onnx",
    )
)
```

### Add New Languages

```python
from tekyerema.config import Config, LangConfig

# Add Yoruba and Igbo
config = Config(
    langs=LangConfig(langs={
        "twi_Latn": "Twi",
        "ewe_Latn": "Ewe",
        "gaa_Latn": "Ga",
        "dag_Latn": "Dagbani",
        "hau_Latn": "Hausa",
        "eng_Latn": "English",
        "yor_Latn": "Yoruba",
        "ibo_Latn": "Igbo",
    })
)
```

## Using with train.py

### Option 1: Import and Use Directly

```python
# In train.py
from tekyerema.config import config

pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(**config.vectorizer.__dict__)),
    ("clf", SGDClassifier(**config.classifier.__dict__))
])

# Access paths
fp32_path = config.paths.fp32_path
int8_path = config.paths.int8_path
```

### Option 2: Pass Config as Parameter

```python
# train.py
def train(config: Config = None):
    if config is None:
        from tekyerema.config import config as default_config
        config = default_config
    
    pipeline = Pipeline([
        ("vectorizer", TfidfVectorizer(**config.vectorizer.__dict__)),
        ("clf", SGDClassifier(**config.classifier.__dict__))
    ])
    # ...
```

### Option 3: Environment Variable Overrides (Future)

```python
import os
from tekyerema.config import Config, VectorizerConfig

def load_config_from_env() -> Config:
    return Config(
        vectorizer=VectorizerConfig(
            max_features=int(os.getenv("MAX_FEATURES", "35000")),
            ngram_range=tuple(map(int, os.getenv("NGRAM_RANGE", "2,4").split(","))),
        )
    )
```

## Common Customization Patterns

### Smaller Model for Edge Deployment

```python
Config(
    vectorizer=VectorizerConfig(max_features=10000, ngram_range=(2, 3)),
    classifier=ClassifierConfig(max_iter=500),
    paths=PathConfig(models_dir="models/edge")
)
```

### Higher Accuracy (More Features, More Iterations)

```python
Config(
    vectorizer=VectorizerConfig(max_features=100000, ngram_range=(2, 5)),
    classifier=ClassifierConfig(alpha=1e-6, max_iter=3000),
    data=DataConfig(train_split_ratio=0.9),
)
```

### Different Quantization

```python
from onnxruntime.quantization import QuantType

Config(
    quantization=QuantizationConfig(weight_type="QUInt8"),  # or QInt8
)
```

## Testing with Custom Configs

```python
# tests/test_config.py
import pytest
from tekyerema.config import Config, VectorizerConfig

def test_small_vocab():
    config = Config(vectorizer=VectorizerConfig(max_features=1000))
    assert config.vectorizer.max_features == 1000

def test_custom_languages():
    config = Config(langs=LangConfig(langs={"eng_Latn": "English"}))
    assert config.langs.codes == ["eng_Latn"]
```

## Serialization (for Experiment Tracking)

```python
import json
from dataclasses import asdict
from tekyerema.config import config

# Convert to dict for logging
config_dict = asdict(config)

# Save to file
with open("config.json", "w") as f:
    json.dump(config_dict, f, indent=2, default=str)

# Load back (requires manual reconstruction for nested dataclasses)
```

## Best Practices

1. **Start with defaults** - Only override what you need
2. **Use frozen=True** - Configs are immutable; create new instances for changes
3. **Keep configs in version control** - Save experiment configs as Python files
4. **Document custom values** - Add comments explaining why values differ from defaults
5. **Test config changes** - Verify training still works with new configs