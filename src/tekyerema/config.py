"""Configuration for Ghanaian language identification model training."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    """Dataset configuration."""
    url: str = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
    archive_name: str = "flores200_dataset.tar.gz"
    dataset_dir: str = "flores200_dataset"
    splits: tuple[str, ...] = ("dev", "devtest")
    train_split_ratio: float = 0.85


@dataclass(frozen=True)
class LangConfig:
    """Language configuration for Ghanaian languages."""
    langs: dict[str, str] = None  # type: ignore[assignment]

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


@dataclass(frozen=True)
class PidginConfig:
    """Pidgin language configuration."""
    data_file: str = "data/pidgin.txt"
    target_chunks: int = 1200


@dataclass(frozen=True)
class LocalCorporaConfig:
    """Configuration for local supplementary language corpora (Ga, Dagbani, Pidgin)."""
    files: dict[str, tuple[str, int]] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.files is None:
            object.__setattr__(self, "files", {
                "Ga": ("data/ga.txt", 3200),
                "Dagbani": ("data/dagbani.txt", 4500),
                "Pidgin": ("data/pidgin.txt", 1400),
            })


@dataclass(frozen=True)
class VectorizerConfig:
    """TF-IDF vectorizer configuration."""
    analyzer: str = "char_wb"
    ngram_range: tuple[int, int] = (2, 5)
    max_features: int = 65000
    sublinear_tf: bool = True
    dtype: str = "float32"


@dataclass(frozen=True)
class ClassifierConfig:
    """SGD Classifier configuration."""
    loss: str = "log_loss"
    alpha: float = 1e-5
    max_iter: int = 1000
    random_state: int = 42


@dataclass(frozen=True)
class ONNXConfig:
    """ONNX export configuration."""
    target_opset: int = 15
    zipmap: bool = False


@dataclass(frozen=True)
class QuantizationConfig:
    """Quantization configuration."""
    weight_type: str = "QInt8"  # QuantType.QInt8


@dataclass(frozen=True)
class ConfidenceConfig:
    """Confidence threshold configuration for routing decisions."""
    threshold: float = 0.65


@dataclass(frozen=True)
class PathConfig:
    """Output paths configuration."""
    models_dir: str = "models"
    fp32_model_name: str = "ghana_lang_router_fp32.onnx"
    int8_model_name: str = "ghana_lang_router_int8.onnx"

    @property
    def fp32_path(self) -> Path:
        return Path(self.models_dir) / self.fp32_model_name

    @property
    def int8_path(self) -> Path:
        return Path(self.models_dir) / self.int8_model_name


@dataclass(frozen=True)
class Config:
    """Main configuration aggregating all sub-configs."""
    data: DataConfig = DataConfig()
    langs: LangConfig = LangConfig()
    local_corpora: LocalCorporaConfig = LocalCorporaConfig()
    vectorizer: VectorizerConfig = VectorizerConfig()
    classifier: ClassifierConfig = ClassifierConfig()
    onnx: ONNXConfig = ONNXConfig()
    quantization: QuantizationConfig = QuantizationConfig()
    paths: PathConfig = PathConfig()
    confidence: ConfidenceConfig = ConfidenceConfig()


# Default config instance
config = Config()
