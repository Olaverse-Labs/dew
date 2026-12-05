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

| Preset | Layers | Use | Status |
|---|---|---|---|
| `dew-1-hybrid` | DeltaNet, DeltaNet, attention, repeated | causal LM (the default) | stable |
| `dew-1-hybrid-light` | DeltaNet, attention, attention, repeated | causal LM, more attention | stable |
| `dew-1-dense` | attention only | causal LM baseline | stable |
| `dew-1-enc-hybrid` | hybrid, bidirectional | encoder (masked LM); used by the YellowMIST encoders | stable |
| `dew-1-enc-dense` | attention only, bidirectional | encoder baseline | stable |
| `dew-1-nap`, `dew-1-napskip`, `dew-1-loop` | hybrid with a Mixture-of-Experts feed-forward ("Nap"), with optional layer skipping and looping | larger models | research |

The research presets are where the full Dew design is heading (Mixture-of-Experts pays off at larger sizes). They are
tested by the self-test but not yet trained at scale; their interfaces may change.

## Results so far

A 3-seed pilot at 15M parameters, on West Africa text (the YellowMIST data), same data and training steps for both:

| Model | masked characters | mark restoration | punctuation F1 | capitals F1 |
|---|---|---|---|---|
| **`dew-1-enc-hybrid`** | **65.89 ± 0.13** | **82.89 ± 0.04** | **36.67 ± 0.35** | **59.07 ± 0.59** |
| transformer encoder (same size) | 64.43 ± 0.19 | 82.44 ± 0.02 | 34.33 ± 1.10 | 57.07 ± 1.44 |

The hybrid wins every test by more than the seed spread. The full YellowMIST encoders and their results per language
are on [Hugging Face](https://huggingface.co/olaverse) (`YellowMIST-Encoder-15M-<region>`). Dew is a research
preview: tested at small sizes (about 15M parameters) so far, not yet at larger scales.

## Checks

```bash
python -m dew.selftest     # chunked == step-by-step maths, presets, Hugging Face round trip, ONNX export
```

On a GPU, `flash-linear-attention` (`pip install "dew-lm[fast]"`) speeds up training; it is checked against the
PyTorch path when installed.

## Built on

- **Gated DeltaNet:** Yang, Kautz and Hatamizadeh, [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)
  (2024). Dew's DeltaNet layers follow this design; the PyTorch path is our own implementation.
- **[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)** for the fast GPU kernels (optional).

## Licence

Apache-2.0.
