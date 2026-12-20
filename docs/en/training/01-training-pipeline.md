# Training Pipeline Overview

The training pipeline (`uv run train`) combines FLORES-200 and local Ghanaian corpora into a balanced 7-language dataset, trains a character n-gram TF-IDF + SGD logistic classifier, evaluates held-out precision/recall/F1, and exports ONNX + JSON artifacts.

## Actual v0.1.0 Evaluation Report (4,960 Held-Out Samples)

```text
              precision    recall  f1-score   support

     Dagbani       0.99      0.98      0.98       675
     English       0.98      0.99      0.98       905
         Ewe       1.00      0.99      0.99       904
          Ga       1.00      0.99      0.99       480
       Hausa       0.99      0.99      0.99       905
      Pidgin       0.99      1.00      0.99       187
         Twi       0.99      0.99      0.99       904

    accuracy                           0.99      4960
   macro avg       0.99      0.99      0.99      4960
weighted avg       0.99      0.99      0.99      4960

SUCCESS! Saved models/ghana_lang_router_int8.onnx (1.74 MB) + models/vocab.json (2.12 MB)

```
