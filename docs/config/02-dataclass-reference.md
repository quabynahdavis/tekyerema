# Dataclass Reference

## DataConfig

```python
@dataclass(frozen=True)
class DataConfig:
    url: str = "[https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz)"
    archive_name: str = "flores200_dataset.tar.gz"
    dataset_dir: str = "flores200_dataset"
    splits: tuple[str, ...] = ("dev", "devtest")
    train_split_ratio: float = 0.85

```

## LangConfig (FLORES-200 Base Languages)

Maps `twi_Latn` (`Twi`), `ewe_Latn` (`Ewe`), `hau_Latn` (`Hausa`), and `eng_Latn` (`English`) from FLORES-200.

## LocalCorporaConfig

Configures local supplementary corpora and per-class chunk targets:

| Language | File Path | Target Chunks |
| --- | --- | --- |
| `Ga` | `data/ga.txt` | `3200` |
| `Dagbani` | `data/dagbani.txt` | `4500` |
| `Pidgin` | `data/pidgin.txt` | `1400` |

## VectorizerConfig

```python
@dataclass(frozen=True)
class VectorizerConfig:
    analyzer: str = "char_wb"
    ngram_range: tuple[int, int] = (2, 5)
    max_features: int = 65000
    sublinear_tf: bool = True
    dtype: str = "float32"

```

## ClassifierConfig

```python
@dataclass(frozen=True)
class ClassifierConfig:
    loss: str = "log_loss"
    alpha: float = 1e-5
    max_iter: int = 1000
    random_state: int = 42

```

## ONNXConfig & PathConfig

* `ONNXConfig`: `target_opset = 15`, `zipmap = False`
* `PathConfig`: exports `models/ghana_lang_router_int8.onnx` and `models/vocab.json`
