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

## Dew or a plain transformer?

Measured on our models at about 15M parameters; your sizes and hardware may differ.

**Where Dew is better**

- **Quality at the same size:** the encoder pilot above, every test won by more than the seed spread.
- **Long context:** at a 2,048-token context, `dew-1-hybrid` reached a lower held-out loss than a same-size
  transformer (4.910 against 5.013), and the gap grew the further into the text it was predicting.
- **Long text on CPU:** past about 2,000 characters the encoder is faster than a same-size transformer
  (4,096 characters: 1.76 s against 2.58 s on one thread, 0.99 s against 1.28 s on four).
- **Memory grows more slowly** (by design): DeltaNet layers keep a fixed-size state instead of a cache that grows with
  the text. The attention layers in the hybrid still grow, so memory still grows, just more slowly.

**Where a transformer is better**

- **Short text on CPU:** the transformer is faster up to about 2,000 characters (128 characters: 19 ms against
  Dew's 31 ms on one thread, 9 ms against 24 ms on four; 512 characters: 100 ms against 142 ms, 37 ms against 86 ms).
  The cost is DeltaNet's per-character state update, read in both directions in the encoder.
- **Training speed:** the hybrid trained about 27% slower than a same-size transformer in our decoder runs on GPU.
- **Maturity:** transformers have years of tooling and optimised kernels everywhere; Dew is a research preview.

Speeds: 8-bit ONNX on a desktop CPU (AMD Ryzen 9 5900XT), measured before our switch to weight-only 8-bit; we will re-measure.
Quantised to 8 bits (weights only), Dew models are the same size as the transformer (about 16 MB at 15M parameters) and agree with full precision on
over 99.9% of decisions in our task models.

**In short:** Dew suits message- and document-length text and long context; for very short inputs where every
millisecond counts (per keystroke), a transformer is faster on CPU today. A lighter variant for short text is on our list.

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
