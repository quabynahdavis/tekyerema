# Benchmark & Evaluation

## Usage

```bash
# Run default 7-language evaluation suite
uv run benchmark

# Classify custom phrases
uv run benchmark "Abeg send me the momo number now" "Me ma wo akye"

```

## Confidence Threshold

Predictions with max softmax probability `>= 0.65` are marked `CONFIDENT`; predictions below `0.65` are flagged as `UNCERTAIN / CODE-SWITCH` to protect downstream ASR or translation routers from routing mixed-language or ambiguous utterances blindly.
