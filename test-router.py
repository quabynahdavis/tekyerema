import os
import time
import numpy as np
import onnxruntime as ort

model_path = os.path.join("models", "ghana_lang_router_int8.onnx")
session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
LABELS = session.get_outputs()[0].name
PROBS = session.get_outputs()[1].name

samples = [
    "Me ma wo akye, wo ho te sen?",          # Twi
    "Ŋdi, aleke nèle?",                        # Ewe
    "Ojekoo, te oyɔɔ tɛŋŋ?",                   # Ga
    "Dasuba, wula ka a be?",                   # Dagbani
    "Ina kwana, yaya aiki?",                   # Hausa
    "Good morning, how is work going today?",  # English
    "Abeg send me the momo number now",        # Code-switched / Pidgin test
]

print(f"{'Input Phrase':<42} | {'Pred':<8} | {'Conf':<6} | {'Latency':<9} | Status")
print("-" * 92)

for text in samples:
    t0 = time.perf_counter()
    inp = np.array([[text.lower()]], dtype=object)
    pred_label, pred_probs = session.run([LABELS, PROBS], {"input": inp})
    ms = (time.perf_counter() - t0) * 1000

    best_lang = str(pred_label[0])
    confidence = float(np.max(pred_probs[0]))
    status = "CONFIDENT" if confidence >= 0.65 else "UNCERTAIN / CODE-SWITCH"

    print(f"{text:<42} | {best_lang:<8} | {confidence:>5.1%} | {ms:>6.2f} ms | {status}")