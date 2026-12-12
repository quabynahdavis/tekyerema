# Datasets & Licensing

Tɛkyerɛma combines two open data sources plus community-curated Ghanaian Pidgin and conversational seed sentences:

| Language | Source | License |
| --- | --- | --- |
| **Twi** (`twi_Latn`) | Meta AI FLORES-200 (`dev` + `devtest`) | CC BY-SA 4.0 |
| **Ewe** (`ewe_Latn`) | Meta AI FLORES-200 (`dev` + `devtest`) | CC BY-SA 4.0 |
| **Hausa** (`hau_Latn`) | Meta AI FLORES-200 (`dev` + `devtest`) | CC BY-SA 4.0 |
| **English** (`eng_Latn`) | Meta AI FLORES-200 (`dev` + `devtest`) | CC BY-SA 4.0 |
| **Ga** (`gaa`) | `Ghana-NLP/GA_ENGLISH_PARALLEL_TEXT` + conversational seeds | CC BY-NC 4.0 |
| **Dagbani** (`dag`) | `ghananlpcommunity/navigation-corpus-dagbani` + `ghanaopenai/dagbani-bible-audio-text-tts` + conversational seeds | CC BY-NC 4.0 |
| **Pidgin** (`pcm`) | Community-curated Ghanaian Pidgin corpus (`data/pidgin.txt`) | CC BY-NC-SA 4.0 |

## Preprocessing & Balancing

1. **Inline Note & URL Stripping:** Removes `#...` crowdsource comments and HTTP/WWW links.
2. **Open-Vowel Normalization:** Maps `ɛ → e` and `ɔ → o` so informal ASCII text matches formal orthography.
3. **Prefix/Suffix Chunking:** Adds 4-word prefix and suffix chunks for sentences with ≥ 6 words to improve short-utterance classification.
4. **Class Balancing:** Caps/balances each class (`~1,400–4,500` chunks) before an 85/15 train/test split so high-resource classes do not drown out low-resource languages.
