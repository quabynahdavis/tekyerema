# FLORES-200 Dataset

## Overview

The [FLORES-200](https://github.com/facebookresearch/flores) dataset from Meta AI provides benchmark data for 200 languages. We use 6 Ghanaian languages from this dataset for language identification.

## Dataset Details

| Property | Value |
|----------|-------|
| **Source** | Meta AI (Facebook Research) |
| **URL** | `https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` |
| **Size** | ~25 MB compressed |
| **License** | CC-BY-SA 4.0 |
| **Languages Used** | 6 (Twi, Ewe, Ga, Dagbani, Hausa, English) |
| **Splits Used** | `dev`, `devtest` |

## Languages

| Code | Name | ISO 639-3 | Script | Region |
|------|------|-----------|--------|--------|
| `twi_Latn` | Twi | `tw` | Latin | Ghana |
| `ewe_Latn` | Ewe | `ee` | Latin | Ghana, Togo |
| `gaa_Latn` | Ga | `gaa` | Latin | Ghana |
| `dag_Latn` | Dagbani | `dag` | Latin | Ghana |
| `hau_Latn` | Hausa | `ha` | Latin | Ghana, Nigeria, Niger |
| `eng_Latn` | English | `en` | Latin | Global |

## Dataset Structure

After extraction:
```
flores200_dataset/
├── dev/
│   ├── twi_Latn.dev
│   ├── ewe_Latn.dev
│   ├── gaa_Latn.dev
│   ├── dag_Latn.dev
│   ├── hau_Latn.dev
│   └── eng_Latn.dev
└── devtest/
    ├── twi_Latn.devtest
    ├── ewe_Latn.devtest
    ├── gaa_Latn.devtest
    ├── dag_Latn.devtest
    ├── hau_Latn.devtest
    └── eng_Latn.devtest
```

Each file contains one sentence per line (~1000-2000 sentences per language per split).

## Data Statistics (Approximate)

| Language | Dev Sentences | Devtest Sentences | Total | After Augmentation |
|----------|---------------|-------------------|-------|-------------------|
| Twi | ~1000 | ~1000 | ~2000 | ~5000 |
| Ewe | ~1000 | ~1000 | ~2000 | ~5000 |
| Ga | ~1000 | ~1000 | ~2000 | ~5000 |
| Dagbani | ~1000 | ~1000 | ~2000 | ~5000 |
| Hausa | ~1000 | ~1000 | ~2000 | ~5000 |
| English | ~1000 | ~1000 | ~2000 | ~5000 |
| **Total** | **~6000** | **~6000** | **~12000** | **~30000** |

*Note: Augmentation creates 2-3x samples per sentence (full + prefix + suffix for texts ≥6 words).*

## Download & Extraction

Handled automatically in `train.py`:

```python
URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
ARCHIVE = "flores200_dataset.tar.gz"

if not os.path.exists("flores200_dataset"):
    urllib.request.urlretrieve(URL, ARCHIVE)
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall()
```

## Preprocessing

### Cleaning (`clean_text`)

```python
def clean_text(text):
    text = re.sub(r"http\S+|www\.\S+", "", text)  # Remove URLs
    text = re.sub(r"\s+", " ", text).strip().lower()  # Normalize
    return text
```

### Augmentation

For each sentence with ≥6 words:
1. Keep full sentence
2. Add first 4 words (prefix)
3. Add last 4 words (suffix)

This helps with short-query robustness at inference time.

## Splits

| Split | Purpose | Size |
|-------|---------|------|
| `dev` | Development/validation | ~1000/language |
| `devtest` | Test/evaluation | ~1000/language |

Combined and split 85/15 per language for train/test.

## License & Attribution

> FLORES-200 is released under CC-BY-SA 4.0. If you use this dataset, please cite:
> 
> ```
> @article{flores200,
>   title={FLORES-200: Evaluation Benchmarks for Low-Resource Machine Translation},
>   author={Team, NLLB and others},
>   journal={arXiv preprint arXiv:2207.04672},
>   year={2022}
> }
> ```

## Alternative Datasets

For future expansion, consider:
- **AfriBERTa** datasets
- **Masakhane** benchmarks
- **Wikipedia** dumps for additional languages
- **Common Voice** for audio-based language ID