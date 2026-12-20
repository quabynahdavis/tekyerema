# Config Module Overview

`src/tekyerema/config.py` centralizes all dataset paths, 7-language definitions, vectorizer hyperparameters, and ONNX export settings in immutable `@dataclass(frozen=True)` objects.

```python
from tekyerema.config import config

print(config.langs.names)             # ['Twi', 'Ewe', 'Ga', 'Dagbani', 'Hausa', 'English']
print(config.local_corpora.files)     # {'Ga': ..., 'Dagbani': ..., 'Pidgin': ...}
print(config.vectorizer.ngram_range)  # (2, 5)
print(config.vectorizer.max_features) # 65000

```
