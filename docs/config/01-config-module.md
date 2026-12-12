# Config Module Overview

## Purpose

The `tekyerema.config` module provides a centralized, typed configuration system for the Ghanaian language identification training pipeline. It replaces hardcoded values in `train.py` with structured, reusable dataclasses.

## Quick Start

```python
from tekyerema.config import config

# Access any configuration value
print(config.data.url)
print(config.langs.codes)
print(config.vectorizer.ngram_range)
print(config.paths.fp32_path)
```

## Design Principles

1. **Type Safety** - Uses `@dataclass(frozen=True)` for immutability and IDE support
2. **Single Source of Truth** - All training parameters defined in one place
3. **Composability** - Nested configs allow granular imports
4. **Discoverability** - Type hints enable autocomplete and documentation

## Module Structure

```
config.py
├── DataConfig          # Dataset settings (URL, splits, ratios)
├── LangConfig          # Language codes and names
├── VectorizerConfig    # TF-IDF parameters
├── ClassifierConfig    # SGD classifier hyperparameters
├── ONNXConfig          # ONNX export settings
├── QuantizationConfig  # Quantization parameters
├── PathConfig          # Output file paths
└── Config              # Root aggregate (default instance: `config`)
```

## Usage Patterns

### Basic Usage (Recommended)

```python
from tekyerema.config import config

# Use default configuration
pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(**config.vectorizer.__dict__)),
    ("clf", SGDClassifier(**config.classifier.__dict__))
])
```

### Custom Configuration

```python
from tekyerema.config import Config, VectorizerConfig, LangConfig

# Override specific settings
custom_config = Config(
    vectorizer=VectorizerConfig(max_features=50000, ngram_range=(3, 5)),
    langs=LangConfig(langs={"twi_Latn": "Twi", "eng_Latn": "English"})
)
```

### Partial Import

```python
from tekyerema.config import VectorizerConfig, ClassifierConfig

vectorizer_cfg = VectorizerConfig()
classifier_cfg = ClassifierConfig()
```

## Integration with train.py

The training script should be updated to use the config module:

```python
# Before (hardcoded)
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=35000)

# After (config-driven)
from tekyerema.config import config
vectorizer = TfidfVectorizer(**config.vectorizer.__dict__)
```

## Benefits

- **Reproducibility** - Config fully captures training setup
- **Experiment Tracking** - Easy to log/diff configurations
- **Testing** - Swap configs for unit tests
- **CLI Integration** - Can add CLI overrides later (e.g., `--vectorizer.max_features`)