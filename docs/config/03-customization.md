# Configuration Customization

Override any dataclass at runtime without modifying library internals:

```python
from tekyerema.config import Config, VectorizerConfig, LocalCorporaConfig

custom = Config(
    vectorizer=VectorizerConfig(max_features=50000, ngram_range=(2, 4)),
    local_corpora=LocalCorporaConfig(files={
        "Ga": ("data/ga.txt", 3000),
        "Dagbani": ("data/dagbani.txt", 3000),
        "Pidgin": ("data/pidgin.txt", 1200),
    }),
)

```
