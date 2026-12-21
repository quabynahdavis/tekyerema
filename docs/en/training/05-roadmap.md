# v0.2.0 Roadmap

This document outlines the planned work for **v0.2.0** after the v0.1.0 release. v0.1.0 established a 7-language, sub-millisecond ONNX baseline; v0.2.0 targets the three gaps recorded in the release notes: Dagbani/Ga domain shift, real code-switch detection, and in-the-wild evaluation.

## Context: Known Gaps After v0.1.0

* **Dagbani and Ga domain shift:** v0.1.0 combines FLORES-200 with open local corpora that skew toward navigation directions, news articles, and religious text. Short conversational greetings (for example `Dasuba, wula ka a be?` for Dagbani) score lower confidence than formal or spatial sentences. See [02-dataset.md](02-dataset.md) and the known-limitations section of [`README.md`](../../../README.md).
* **Proxy-only code-switch flag:** The current `UNCERTAIN / CODE-SWITCH` status in [04-benchmark.md](04-benchmark.md) is derived only from the maximum class probability against `ConfidenceConfig.threshold` (default `0.65`, defined in `src/tekyerema/config.py`). It is a low-confidence proxy, not a detected code-switch.
* **Curated-prompt evaluation:** v0.1.0 is validated on 4,960 held-out FLORES/local samples (macro F1 `0.99`) plus a small set of curated prompts. Noisy WhatsApp, SMS, and social-media transcripts have not yet been evaluated.

## 1. Dagbani & Ga Domain Coverage

Goal: reduce the conversational domain gap for Dagbani and Ga without changing the existing 7-language label set.

* Expand native-speaker conversational corpora for Dagbani (`data/dagbani.txt`) and Ga (`data/ga.txt`) covering greetings, everyday dialogue, and messaging-style turns, with provenance documented in [`NOTICE.md`](../../../NOTICE.md).
* Re-run cleaning, open-vowel normalization, 4-word prefix/suffix chunking, and class balancing as described in [02-dataset.md](02-dataset.md), keeping the per-class 85/15 split.
* Add a dedicated held-out conversational split to training evaluation so short greetings are measured separately from FLORES-style sentences and improvements are not hidden by in-domain averages.
* Review whether the current 4-word prefix/suffix augmentation suits short conversational turns or needs tuning for this domain.

## 2. Real Code-Switch Detection

Goal: distinguish genuine mixed-language utterances from generic low-confidence predictions, rather than overloading a single confidence threshold.

* Add an explicit `CODE_SWITCH` routing signal backed by mixed-language evidence. Candidate designs include segment/window-level language hypotheses, token-level evidence from the existing character n-gram feature space, and probability entropy/margin scores.
* Separate the two statuses in benchmark and CLI output: `UNCERTAIN` for low-confidence predictions and `CODE_SWITCH` for detected language mixing.
* Keep `ConfidenceConfig.threshold` in `src/tekyerema/config.py` as the configurable confidence gate for `CONFIDENT` vs `UNCERTAIN`; document any new settings alongside it in the [config reference](../config/02-dataclass-reference.md).
* Curate an annotated code-switch evaluation set (for example Pidgin-English and Twi-English sentences with boundary annotations) with licensing appropriate for test-only inclusion.
* Preserve the current runtime dependency boundary: `numpy` + `onnxruntime` only, with no scikit-learn requirement at inference.

## 3. In-the-Wild Evaluation

Goal: measure real degradation outside curated prompts and held-out corpus splits.

* Assemble a held-out in-the-wild test set of noisy WhatsApp/SMS/social-media-style utterances with human-annotated labels, kept strictly separate from training data.
* Report per-language precision, recall, F1, macro/weighted F1, overall accuracy, confusion matrix, confidence calibration (expected calibration error), confidence distribution, and latency.
* Measure latency on the reference Intel Core i3 CPU (`CPUExecutionProvider`) and record p50/p95 figures for the README benchmark table.
* Document observed failure modes and refresh the README known-limitations section with the new evidence.

## 4. Release & Documentation

* Publish measured v0.2.0 numbers in [`README.md`](../../../README.md), the training docs, and a new `docs/en/CHANGELOG.md` entry.
* Update [`NOTICE.md`](../../../NOTICE.md) with licensing and attribution for any added corpora or evaluation sets.
* Keep the v0.1.0 `docs/en/OVERVIEW.md` domain index in sync when topic files are added.

## Acceptance Criteria (Proposed)

Targets below are proposed for confirmation at the start of v0.2.0 implementation; each must be measured on data excluded from training.

| Area | Proposed Criterion | Measurement |
| --- | --- | --- |
| Dagbani & Ga domain shift | Dagbani and Ga each reach F1 `>= 0.90` on the new held-out conversational split, and their short-greeting prompts classify `CONFIDENT` at the default `0.65` threshold | Held-out conversational split and `uv run benchmark` |
| Real code-switch detection | `CODE_SWITCH` precision and recall each `>= 0.80` on the annotated code-switch set, with the flag no longer emitted purely from low confidence | Annotated code-switch evaluation script |
| In-the-wild evaluation | Macro F1 `>= 0.90` on the held-out in-the-wild set, with no language below `0.80` F1 and expected calibration error `<= 0.10` | Human-labeled in-the-wild test set |
| Latency | p95 inference latency `<= 1.0 ms` per query on the reference Intel Core i3 CPU | Benchmark latency report |
| Footprint & dependencies | Quantized ONNX model `<= 2.0 MB`, `vocab.json` `<= 2.5 MB`, and runtime dependencies limited to `numpy` + `onnxruntime` | Artifact sizes and dependency check |
| Documentation | README, training docs, `NOTICE.md`, and `docs/en/CHANGELOG.md` updated with measured v0.2.0 results | Documentation review |

## Related Documents

* [`README.md`](../../../README.md) — current release metrics and known limitations
* [`02-dataset.md`](02-dataset.md) — current corpora, licensing, and preprocessing
* [`04-benchmark.md`](04-benchmark.md) — benchmark CLI and confidence threshold behavior
* [`NOTICE.md`](../../../NOTICE.md) — dataset attribution and provenance
