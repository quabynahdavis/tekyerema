# Dataclass Reference

## DataConfig

Dataset configuration for FLORES-200.

```python
@dataclass(frozen=True)
class DataConfig:
    url: str = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
    archive_name: str = "flores200_dataset.tar.gz"
    dataset_dir: str = "flores200_dataset"
    splits: tuple[str, ...] = ("dev", "devtest")
    train_split_ratio: float = 0.85
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `url` | `str` | FLORES-200 URL | Dataset download URL |
| `archive_name` | `str` | `"flores200_dataset.tar.gz"` | Local archive filename |
| `dataset_dir` | `str` | `"flores200_dataset"` | Extracted dataset directory |
| `splits` | `tuple[str, ...]` | `("dev", "devtest")` | Dataset splits to use |
| `train_split_ratio` | `float` | `0.85` | Train/test split ratio |

## LangConfig

Language configuration for 6 Ghanaian languages.

```python
@dataclass(frozen=True)
class LangConfig:
    langs: dict[str, str] = None  # Set in __post_init__

    def __post_init__(self):
        if self.langs is None:
            object.__setattr__(self, "langs", {
                "twi_Latn": "Twi",
                "ewe_Latn": "Ewe",
                "gaa_Latn": "Ga",
                "dag_Latn": "Dagbani",
                "hau_Latn": "Hausa",
                "eng_Latn": "English",
            })

    @property
    def codes(self) -> list[str]:
        return list(self.langs.keys())

    @property
    def names(self) -> list[str]:
        return list(self.langs.values())
```

| Property | Type | Description |
|----------|------|-------------|
| `codes` | `list[str]` | Language codes (e.g., `"twi_Latn"`) |
| `names` | `list[str]` | Human-readable names (e.g., `"Twi"`) |

### Default Languages

| Code | Name |
|------|------|
| `twi_Latn` | Twi |
| `ewe_Latn` | Ewe |
| `gaa_Latn` | Ga |
| `dag_Latn` | Dagbani |
| `hau_Latn` | Hausa |
| `eng_Latn` | English |

## VectorizerConfig

TF-IDF vectorizer configuration.

```python
@dataclass(frozen=True)
class VectorizerConfig:
    analyzer: str = "char_wb"
    ngram_range: tuple[int, int] = (2, 4)
    max_features: int = 35000
    sublinear_tf: bool = True
    dtype: str = "float32"
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `analyzer` | `str` | `"char_wb"` | Character n-grams with word boundaries |
| `ngram_range` | `tuple[int, int]` | `(2, 4)` | N-gram range (2-4 chars) |
| `max_features` | `int` | `35000` | Vocabulary size limit |
| `sublinear_tf` | `bool` | `True` | Apply log(1 + tf) scaling |
| `dtype` | `str` | `"float32"` | Output dtype for ONNX compatibility |

**Pass to TfidfVectorizer:** `TfidfVectorizer(**config.vectorizer.__dict__)`

## ClassifierConfig

SGD Classifier configuration.

```python
@dataclass(frozen=True)
class ClassifierConfig:
    loss: str = "log_loss"
    alpha: float = 1e-5
    max_iter: int = 1000
    random_state: int = 42
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `loss` | `str` | `"log_loss"` | Logistic regression loss |
| `alpha` | `float` | `1e-5` | L2 regularization strength |
| `max_iter` | `int` | `1000` | Maximum iterations |
| `random_state` | `int` | `42` | Random seed for reproducibility |

**Pass to SGDClassifier:** `SGDClassifier(**config.classifier.__dict__)`

## ONNXConfig

ONNX export configuration.

```python
@dataclass(frozen=True)
class ONNXConfig:
    target_opset: int = 15
    zipmap: bool = False
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `target_opset` | `int` | `15` | ONNX opset version |
| `zipmap` | `bool` | `False` | Disable zipmap for simpler output |

**Used in:** `convert_sklearn(pipeline, initial_types=..., target_opset=config.onnx.target_opset, options={... "zipmap": config.onnx.zipmap})`

## QuantizationConfig

Dynamic quantization configuration.

```python
@dataclass(frozen=True)
class QuantizationConfig:
    weight_type: str = "QInt8"  # QuantType.QInt8
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `weight_type` | `str` | `"QInt8"` | Weight quantization type |

**Used in:** `quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)`

## PathConfig

Output file paths.

```python
@dataclass(frozen=True)
class PathConfig:
    models_dir: str = "models"
    fp32_model_name: str = "ghana_lang_router_fp32.onnx"
    int8_model_name: str = "ghana_lang_router_int8.onnx"

    @property
    def fp32_path(self) -> Path:
        return Path(self.models_dir) / self.fp32_model_name

    @property
    def int8_path(self) -> Path:
        return Path(self.models_dir) / self.int8_model_name
```

| Field/Property | Type | Default | Description |
|----------------|------|---------|-------------|
| `models_dir` | `str` | `"models"` | Output directory |
| `fp32_model_name` | `str` | `"ghana_lang_router_fp32.onnx"` | FP32 model filename |
| `int8_model_name` | `str` | `"ghana_lang_router_int8.onnx"` | INT8 model filename |
| `fp32_path` | `Path` | `models/ghana_lang_router_fp32.onnx` | Full FP32 path |
| `int8_path` | `Path` | `models/ghana_lang_router_int8.onnx` | Full INT8 path |

## Config (Root)

Aggregate configuration.

```python
@dataclass(frozen=True)
class Config:
    data: DataConfig = DataConfig()
    langs: LangConfig = LangConfig()
    vectorizer: VectorizerConfig = VectorizerConfig()
    classifier: ClassifierConfig = ClassifierConfig()
    onnx: ONNXConfig = ONNXConfig()
    quantization: QuantizationConfig = QuantizationConfig()
    paths: PathConfig = PathConfig()

# Default instance
config = Config()
```

Access any sub-config: `config.data`, `config.langs`, `config.vectorizer`, etc.