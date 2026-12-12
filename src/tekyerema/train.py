import os
import re
import tarfile
import urllib.request

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
ARCHIVE = "flores200_dataset.tar.gz"
os.makedirs("models", exist_ok=True)

if not os.path.exists("flores200_dataset"):
    print("Downloading FLORES-200 dataset (~25MB)...")
    urllib.request.urlretrieve(URL, ARCHIVE)
    print("Extracting dataset...")
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall()

LANGS = {
    "twi_Latn": "Twi",
    "ewe_Latn": "Ewe",
    "gaa_Latn": "Ga",
    "dag_Latn": "Dagbani",
    "hau_Latn": "Hausa",
    "eng_Latn": "English",
}

def clean_text(text):
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

X_train, y_train, X_test, y_test = [], [], [], []

print("Loading & cleaning Ghanaian language text...")
for code, name in LANGS.items():
    texts = []
    for split in ["dev", "devtest"]:
        filepath = os.path.join("flores200_dataset", split, f"{code}.{split}")
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                cleaned = clean_text(line)
                if len(cleaned) > 0:
                    texts.append(cleaned)

    chunks = []
    for t in texts:
        words = t.split()
        chunks.append(t)
        if len(words) >= 6:
            chunks.append(" ".join(words[:4]))
            chunks.append(" ".join(words[-4:]))

    split_idx = int(len(chunks) * 0.85)
    X_train.extend(chunks[:split_idx])
    y_train.extend([name] * split_idx)
    X_test.extend(chunks[split_idx:])
    y_test.extend([name] * (len(chunks) - split_idx))

pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=35000,
        sublinear_tf=True,
        dtype=np.float32
    )),
    ("clf", SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=1000,
        random_state=42
    ))
])

print("Training multilingual router on CPU...")
pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
print("\n--- Evaluation Report ---")
print(classification_report(y_test, preds))

fp32_path = os.path.join("models", "ghana_lang_router_fp32.onnx")
int8_path = os.path.join("models", "ghana_lang_router_int8.onnx")

initial_type = [("input", StringTensorType([None, 1]))]
onnx_model = convert_sklearn(
    pipeline,
    initial_types=initial_type,
    target_opset=15,
    options={id(pipeline): {"zipmap": False}}
)

with open(fp32_path, "wb") as f:
    f.write(onnx_model.SerializeToString())

quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)

size_mb = os.path.getsize(int8_path) / (1024 * 1024)
print(f"\nSUCCESS! Saved {int8_path} ({size_mb:.2f} MB)")