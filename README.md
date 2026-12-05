# Dew

Dew is a small-model architecture family: Gated DeltaNet layers (a linear-time recurrent memory) mixed with attention,
with optional extras for thinking longer on hard words. It runs as a causal language model or as a bidirectional
encoder, plugs into Hugging Face `transformers`, and exports to ONNX.

```bash
pip install dew-lm            # PyTorch only
pip install "dew-lm[hf]"      # + transformers Auto classes
pip install "dew-lm[export]"  # + ONNX export
```

```python
from dew import DewForCausalLM, dew_config, fit_params

cfg = fit_params(dew_config("dew-1-hybrid", vocab_size=16384), 15_000_000)   # size it to ~15M parameters
model = DewForCausalLM(cfg)
```

## Presets

| Preset | Layers | Use |
|---|---|---|
| `dew-1-hybrid` | DeltaNet, DeltaNet, attention, repeated | causal LM (the default) |
| `dew-1-hybrid-light` | DeltaNet, attention, attention, repeated | causal LM, more attention |
| `dew-1-dense` | attention only | causal LM baseline |
| `dew-1-enc-hybrid` | hybrid, bidirectional | encoder (masked LM) |
| `dew-1-enc-dense` | attention only, bidirectional | encoder baseline |
| `dew-1-nap`, `dew-1-napskip`, `dew-1-loop` | hybrid with the Nap mixture-of-experts feed-forward, skipping and looping | research |

The YellowMIST models ([olaverse on Hugging Face](https://huggingface.co/olaverse)) are built on Dew.

## Checks

```bash
python -m dew.selftest     # chunked == step-by-step maths, presets, Hugging Face round trip, ONNX export
```

On a GPU, `flash-linear-attention` (`pip install "dew-lm[fast]"`) speeds up training; it is checked against the
PyTorch path when installed.

## Licence

Apache-2.0.
