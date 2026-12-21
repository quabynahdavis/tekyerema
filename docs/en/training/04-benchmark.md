# Benchmark & Evaluation

## Usage

```bash
# Run default 7-language evaluation suite
uv run benchmark

# Classify custom phrases
uv run benchmark "Abeg send me the momo number now" "Me ma wo akye"

```

## Confidence Threshold

Predictions with max softmax probability `>= 0.65` are marked `CONFIDENT`; predictions below `0.65` are flagged as `UNCERTAIN / CODE-SWITCH` to protect downstream ASR or translation routers from routing ambiguous utterances blindly.

The cutoff is configurable through `ConfidenceConfig.threshold` in `src/tekyerema/config.py` (default `0.65`, exposed via `Config.confidence.threshold`), which `format_results()` in `src/tekyerema/benchmark.py` reads instead of hardcoding the value.

> **Note:** `UNCERTAIN / CODE-SWITCH` is a low-confidence **proxy signal**, not a true detected code-switch. The status comes solely from the top-class softmax probability, so short, noisy, out-of-domain, or genuinely ambiguous text can trigger it just as mixed-language input can. v0.1.0 performs no token- or span-level language identification to confirm code-switching; real code-switch detection is planned for v0.2.0 (see [`05-roadmap.md`](05-roadmap.md)).
