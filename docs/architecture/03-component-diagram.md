# Component Diagram

## Package Structure

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Package: tekyerema                            │
│                                                                         │
│  ┌─────────────────────────┐                                            │
│  │    tekyerema.config     │◀────────────────────────┐                  │
│  │  - DataConfig           │                         │                  │
│  │  - LangConfig           │                         │                  │
│  │  - LocalCorporaConfig   │                         │                  │
│  │  - VectorizerConfig     │                         │                  │
│  │  - ClassifierConfig     │                         │                  │
│  │  - ONNXConfig           │                         │                  │
│  │  - PathConfig           │                         │                  │
│  └───────────▲─────────────┘                         │                  │
│              │                                       │                  │
│              ├───────────────────┬───────────────────┼──────────────┐   │
│              │                   │                   │              │   │
│  ┌───────────┴───────────┐ ┌─────┴─────────────┐ ┌───┴──────────┐   │   │
│  │    tekyerema.data     │ │  tekyerema.model  │ │tekyerema.    │   │   │
│  │  - ensure_dataset()   │ │  - create_        │ │export        │   │   │
│  │  - clean_text()       │ │    pipeline()     │ │- save_vocab  │   │   │
│  │  - augment_chunks()   │ │  - train_model()  │ │- convert_to_ │   │   │
│  │  - load_local_corpus()│ └─────────▲─────────┘ │  onnx()      │   │   │
│  │  - prepare_training_  │           │           └───┬──────────┘   │   │
│  │    data()             │           │               │              │   │
│  └───────────▲───────────┘           │               │ creates      │   │
│              │                       │               ▼              │   │
│              └───────────┐           │       ┌───────────────────┐  │   │
│                          │           │       │ Model Artifacts   │  │   │
│                    ┌─────┴───────────┴──┐    │ - *_int8.onnx     │  │   │
│                    │  tekyerema.train   │    │ - vocab.json      │  │   │
│                    │  - main()          │    └────────▲──────────┘  │   │
│                    └────────────────────┘             │             │   │
│                                                       │ reads       │   │
│  ┌──────────────────────────────────────────┐         │             │   │
│  │           tekyerema.benchmark            │─────────┘             │   │
│  │  - CharWbVectorizer                      │                       │   │
│  │  - load_session() / run_inference()      │                       │   │
│  └──────────────────────────────────────────┘                       │   │
└─────────────────────────────────────────────────────────────────────────┘

```
