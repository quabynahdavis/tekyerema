# Data Flow

## End-to-End Training Flow

```
┌─────────────────────────┐     ┌──────────────────────────────┐
│      FLORES-200         │     │     Local Balanced Corpora   │
│  Twi, Ewe, Hausa, Eng   │     │   ga.txt, dagbani.txt,       │
│     (dev + devtest)     │     │         pidgin.txt           │
└────────────┬────────────┘     └──────────────┬───────────────┘
             │                                 │
             └────────────────┬────────────────┘
                              ▼
                  ┌───────────────────────┐
                  │     clean_text()      │
                  │ • strip #notes & URLs │
                  │ • lowercase           │
                  │ • normalize ɛ→e, ɔ→o  │
                  └───────────┬───────────┘
                              ▼
                  ┌───────────────────────┐
                  │   augment_chunks()    │
                  │ • full sentence       │
                  │ • 4-word prefix/suffix│
                  │ • balance per class   │
                  └───────────┬───────────┘
                              ▼
                  ┌───────────────────────┐
                  │   85/15 Split         │
                  │   (per language)      │
                  └───────────┬───────────┘
                              ▼
                  ┌───────────────────────┐
                  │   TfidfVectorizer     │
                  │  char_wb (2, 5)       │
                  │  max_features=65000   │
                  └───────────┬───────────┘
                              ▼
                  ┌───────────────────────┐
                  │    SGDClassifier      │
                  │  log_loss + L2        │
                  └───────────┬───────────┘
                              ▼
           ┌──────────────────┴──────────────────┐
           ▼                                     ▼
┌─────────────────────┐               ┌─────────────────────┐
│  models/vocab.json  │               │  models/*.onnx      │
│     (2.12 MB)       │               │     (1.74 MB)       │
└─────────────────────┘               └─────────────────────┘

```

## Runtime Inference Flow

```
Raw input string
       │
       ▼
CharWbVectorizer.transform(text)  ──▶  float32[1, 65000]
       │
       ▼
ort.InferenceSession.run()        ──▶  labels[1], probs[1, 7]
       │
       ▼
Confidence check (>= 0.65)        ──▶  Pred + Conf + Latency + Status

```
