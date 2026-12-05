"""python -m dew.selftest [--speed] [--out report.json]

Checks (exit code 1 if any fails):
  ops        chunked PyTorch == one-word-at-a-time recurrence; fla == PyTorch on GPU (if installed)
  nap        a napping word changes nothing later on (DeltaNet and attention)
  presets    each causal preset trains a step, and full-sequence logits == step-by-step logits
  encoder    encoder presets see both sides, padding changes nothing, masked LM trains, HF round trip
  hf         save_pretrained / AutoModelForCausalLM.from_pretrained round trip, generate()
  onnx       ONNX step model (fp32) == PyTorch; int8 export size
  --speed    training tokens/s and peak memory on GPU at Glide size (d 320, vocab 16384, 15.2M)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import torch

from . import PRESETS, DewForCausalLM, DewForMaskedLM, dew_config, fit_params
from .modeling_dew import DewAttention, DewGatedDeltaNet, rope_tables
from . import ops as OPS
from .ops import chunk_reference, fla_available, gated_delta_rule, l2norm, recurrent_reference, unit_lower_inverse

R: dict = {}
FAIL: list = []


def check(name, ok, detail=""):
    R[name] = {"ok": bool(ok), "detail": detail}
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rand_delta(B, T, H, K, device, dtype=torch.float32, nap=0.3, seed=0):
    g_ = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g_)            # noqa: E731
    q, k = l2norm(r(B, T, H, K)), l2norm(r(B, T, H, K))
    v = r(B, T, H, K)
    g = -torch.rand(B, T, H, generator=g_) * 0.5
    beta = torch.rand(B, T, H, generator=g_)
    awake = (torch.rand(B, T, 1, generator=g_) > nap).float()
    g, beta = g * awake, beta * awake
    return [x.to(device, dtype) for x in (q, k, v, g, beta)]


def test_ops():
    q, k, v, g, beta = rand_delta(2, 150, 3, 16, "cpu")
    a = chunk_reference(q, k, v, g, beta, 16 ** -0.5)
    b = recurrent_reference(q, k, v, g, beta)
    check("ops: chunk == recurrent (cpu fp32)", (a - b).abs().max() < 1e-4, f"max diff {(a - b).abs().max():.2e}")
    # exportable inverse == triangular solve, on the A the chunked rule really builds (chunk 64, long input)
    q2, k2, v2, g2, b2 = rand_delta(1, 4096, 2, 64, "cpu", nap=0.0, seed=3)
    ref = chunk_reference(q2, k2, v2, g2, b2, 64 ** -0.5)
    OPS.EXPORT_SAFE = True
    try:
        alt = chunk_reference(q2, k2, v2, g2, b2, 64 ** -0.5)
    finally:
        OPS.EXPORT_SAFE = False
    d = (alt - ref).abs().max().item()
    check("ops: exportable inverse == triangular solve (4096 chars)", d < 1e-3 and bool(torch.isfinite(alt).all()), f"max diff {d:.2e}")
    for C in (16, 32):                                       # chunk size changes speed, not the result
        dc = (chunk_reference(q2, k2, v2, g2, b2, 64 ** -0.5, chunk=C) - ref).abs().max().item()
        check(f"ops: chunk {C} == chunk 64 (4096 chars)", dc < 1e-3, f"max diff {dc:.2e}")
    if torch.cuda.is_available():
        if fla_available():
            q, k, v, g, beta = rand_delta(2, 512, 5, 64, "cuda", torch.bfloat16)
            ref = chunk_reference(q.float(), k.float(), v.float(), g.float(), beta.float(), 64 ** -0.5)
            out = gated_delta_rule(q, k, v, g, beta, impl="fla").float()
            rel = ((out - ref).norm() / ref.norm()).item()
            check("ops: fla == PyTorch (cuda bf16)", rel < 3e-2, f"relative error {rel:.2e}")
            R["fla"] = rel < 3e-2
        else:
            print("fla not installed: training uses the PyTorch chunked path", flush=True)
            R["fla"] = False


def test_nap_invariance():
    from .configuration_dew import DewConfig
    c = DewConfig(hidden_size=48, num_attention_heads=3, vocab_size=50)
    torch.manual_seed(0)
    T = 20
    m = torch.ones(1, T)
    m[0, [3, 7, 8, 12]] = 0
    cos, sin = rope_tables(torch.arange(T), c.head_dim, c.rope_theta)
    for name, mod in (("deltanet", DewGatedDeltaNet(c)), ("attention", DewAttention(c))):
        mod.eval()
        x = torch.randn(1, T, 48)
        x2 = x.clone()
        x2[0, [3, 7, 8, 12]] = torch.randn(4, 48) * 5
        with torch.no_grad():
            a, b = mod(x, m, cos, sin), mod(x2, m, cos, sin)
        later_awake = [t for t in range(T) if m[0, t] == 1 and t > 3]
        d = (a[0, later_awake] - b[0, later_awake]).abs().max().item()
        check(f"nap: napping words leave no trace ({name})", d < 1e-5, f"max change {d:.1e}")


def tiny(preset):
    cfg = dew_config(preset, vocab_size=97, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                     expert_intermediate_size=32, shared_intermediate_size=64, intermediate_size=128)
    torch.manual_seed(1)
    lm = DewForCausalLM(cfg)
    if lm.model.doors is not None:                         # make some words nap so the test covers it
        for dl in lm.model.doors:
            dl.bias.data.fill_(0.0)
            dl.weight.data.normal_(0, 0.5)
    return lm


def test_presets():
    for p in [k for k, v in PRESETS.items() if v.get("causal", True)]:
        lm = tiny(p)
        ids = torch.randint(0, 97, (2, 70))
        lm.train()
        for warm, cap in ((True, 0), (False, 0), (False, 1)):
            out = lm(ids, labels=ids, warm=warm, pass_cap=cap)
            out.loss.backward()
        grads = sum(int(p_.grad is not None) for p_ in lm.parameters())
        lm.eval()
        with torch.no_grad():
            full = lm(ids[:1, :40]).logits[0]
            st = lm.init_state(1)
            steps = []
            for t in range(40):
                lg, st = lm.step(ids[0, t:t + 1], torch.tensor([t]), st)
                steps.append(lg[0])
            d = (torch.stack(steps) - full).abs().max().item()
            stats = lm(ids).router_stats.tolist()
        check(f"preset {p}: trains, step == full", d < 2e-4 and grads > 0,
              f"max diff {d:.1e}, params with grad {grads}, stats {[round(s, 2) for s in stats]}")


def test_hf():
    try:
        import transformers  # noqa: F401
        from transformers import AutoModelForCausalLM
    except Exception as e:
        check("hf: transformers round trip", True, f"skipped ({type(e).__name__})")
        return
    lm = tiny("dew-1-loop").eval()
    with tempfile.TemporaryDirectory() as d:
        lm.save_pretrained(d)
        cfg = json.load(open(os.path.join(d, "config.json")))
        lm2 = AutoModelForCausalLM.from_pretrained(d).eval()
        ids = torch.randint(0, 97, (1, 12))
        with torch.no_grad():
            diff = (lm(ids).logits - lm2(ids).logits).abs().max().item()
            gen = lm2.generate(ids, max_new_tokens=5, do_sample=False, pad_token_id=0)
    check("hf: save/load + generate", cfg["model_type"] == "dew" and diff < 1e-6 and gen.shape[1] == 17,
          f"model_type {cfg['model_type']}, diff {diff:.1e}, generated {gen.shape[1] - 12} tokens")


def test_onnx():
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        check("onnx", True, "skipped (onnxruntime missing)")
        return
    from .export import export_onnx, verify_onnx
    for p in ("dew-1-loop", "dew-1-nap"):
        lm = tiny(p)
        with tempfile.TemporaryDirectory() as d:
            r = export_onnx(lm, d, name=p)
            diff = verify_onnx(lm, r["onnx"])
            diff8 = verify_onnx(lm, r["int8"])
        check(f"onnx {p}: step model == PyTorch", diff < 1e-3,
              f"fp32 max diff {diff:.1e} · int8 max diff {diff8:.2f} · {r['onnx_mb']:.2f} MB / int8 {r['int8_mb']:.2f} MB")


def speed(batch=64, T=512, steps=12):
    if not torch.cuda.is_available():
        return
    from .configuration_dew import DewConfig  # noqa: F401
    target = 15_160_640
    rows = {}
    for p in ("dew-1-dense", "dew-1-nap", "dew-1-loop"):
        cfg = fit_params(dew_config(p, vocab_size=16384, hidden_size=320, num_attention_heads=5, intermediate_size=864), target)
        lm = DewForCausalLM(cfg).cuda()
        n = sum(x.numel() for x in lm.parameters())
        opt = torch.optim.AdamW(lm.parameters(), lr=1e-3, fused=True)
        fwd = torch.compile(lm)
        ids = torch.randint(0, 16384, (batch, T), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        for i in range(steps):
            if i == 2:
                torch.cuda.synchronize()
                t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fwd(ids, labels=ids)
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tps = batch * T * (steps - 2) / (time.time() - t0)
        rows[p] = {"params_m": round(n / 1e6, 2), "tok_s_k": round(tps / 1e3), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   "layout": cfg.describe(), "expert_ff": cfg.expert_intermediate_size}
        print(p, rows[p], flush=True)
        del lm, opt, fwd
        torch.cuda.empty_cache()
    R["speed"] = rows


def test_encoder():
    for p in [k for k, v in PRESETS.items() if not v.get("causal", True)]:
        cfg = dew_config(p, vocab_size=97, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                         expert_intermediate_size=32, shared_intermediate_size=64, intermediate_size=128)
        torch.manual_seed(1)
        m = DewForMaskedLM(cfg)
        ids = torch.randint(1, 97, (2, 50))
        labels = torch.full_like(ids, -100)
        labels[:, ::7] = ids[:, ::7]
        m.train()
        m(ids, labels=labels).loss.backward()
        grads = sum(int(q.grad is not None) for q in m.parameters())
        m.eval()
        with torch.no_grad():
            a = m(ids).logits
            ids2 = ids.clone()
            ids2[:, -1] = (ids2[:, -1] + 1) % 97
            sees_right = (m(ids2).logits[:, 0] - a[:, 0]).abs().max().item()       # first word sees the last
            pad = torch.cat([ids, torch.zeros(2, 13, dtype=ids.dtype)], 1)
            mask = torch.cat([torch.ones(2, 50), torch.zeros(2, 13)], 1)
            pd = (m(pad, attention_mask=mask).logits[:, :50] - a).abs().max().item()
        bi = [mod for mod in m.modules() if type(mod).__name__ == "DewBiGatedDeltaNet"]
        if bi:                                               # batched directions == the two run separately
            x = torch.randn(2, 50, cfg.hidden_size)
            with torch.no_grad():
                sep = bi[0].fwd(x, None) + bi[0].bwd(x.flip(1), None).flip(1)
                db = (bi[0](x, None) - sep).abs().max().item()
            check(f"encoder {p}: batched directions == separate", db < 1e-4, f"max diff {db:.1e}")
        check(f"encoder {p}: both sides, padding-safe, trains", sees_right > 1e-4 and pd < 2e-4 and grads > 0,
              f"right-context effect {sees_right:.1e}, padded diff {pd:.1e}, params with grad {grads}")
        _encoder_onnx(m, p)
    if not _hf_ok():
        return
    from transformers import AutoModelForMaskedLM
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d)
        m2 = AutoModelForMaskedLM.from_pretrained(d).eval()
        with torch.no_grad():
            diff = (m2(ids).logits - m(ids).logits).abs().max().item()
    check("encoder hf round trip", diff < 1e-5, f"max diff {diff:.1e}")


def _encoder_onnx(m, name=""):
    """The encoder exports to ONNX at a fixed length and matches PyTorch (the on-device path)."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: encoder ONNX check skipped", flush=True)
        return

    class W(torch.nn.Module):
        def __init__(self, enc):
            super().__init__()
            self.enc = enc

        def forward(self, ids):
            return self.enc(ids)[0]
    w = W(m.model).eval()
    for L, C in ((150, 16), (150, 64), (700, 32)):
        OPS.CHUNK = C
        ids = torch.randint(1, 97, (1, L))
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            f = f"{d}/enc.onnx"
            torch.onnx.export(w, (ids,), f, input_names=["ids"], output_names=["h"], opset_version=17, dynamo=False)
            got = ort.InferenceSession(f, providers=["CPUExecutionProvider"]).run(None, {"ids": ids.numpy()})[0]
            ref = w(ids).numpy()
        diff = float(abs(got - ref).max())
        check(f"encoder {name} ONNX == PyTorch ({L} chars, chunk {C})", diff < 1e-3, f"max diff {diff:.1e}")
    OPS.CHUNK = 64


def _hf_ok():
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    for t in (test_ops, test_nap_invariance, test_presets, test_encoder, test_hf, test_onnx):
        try:
            t()
        except Exception as e:
            import traceback
            traceback.print_exc()
            check(t.__name__, False, f"{type(e).__name__}: {e}")
    if a.speed:
        try:
            speed()
        except Exception as e:
            import traceback
            traceback.print_exc()
            check("speed", False, f"{type(e).__name__}: {e}")
    if a.out:
        json.dump(R, open(a.out, "w"), indent=1, default=str)
    print("SELFTEST", "FAILED: " + ", ".join(FAIL) if FAIL else "PASSED", flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
