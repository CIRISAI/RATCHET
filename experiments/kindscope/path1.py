#!/usr/bin/env python3
"""PATH-1: how narrow is the path one token takes through GoldWorm, and can it be predicted before it is computed?

For a window of 128 bytes, the LAST position is the token being generated (what a phone computes per token; the
earlier positions are cached). Its path is a set of MLP hidden units and attention heads at that position. Removing
the others (zeroing them at that position only) changes the next-byte distribution by a KL divergence.

  oracle path    units ranked by their contribution at that position in the full run: |gelu(a_n)| * ||W_proj[:, n]||,
                 ranked over all 4,608 units of the six blocks together; heads by the norm of their written output
  random path    the same number of units drawn at random (the control)
  predicted path units ranked by a predictor that reads only the state entering each block (before the block's
                 first MLP matrix would be read): a rank-r linear map from the normalised state to |gelu(a)|, fitted
                 on FIT windows, times ||W_proj[:, n]||

Usage: python3 path1.py <fit_text> <score_text> <out.json> [--n 400] [--fit 2000] [--rank 32] [--check-engine]
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "wasm"))
import native  # noqa: E402

D, NL, NH, FF = 192, 6, 4, 768
HD = D // NH
T = 128
FRACS = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
EPS_KL = (0.01, 0.05)
GC = np.float32(0.7978845608028654)


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


W = {k: np.asarray(v, dtype=np.float32) for k, v in native.read_safetensors(native.MODEL).items()}
WTE = W["wte.weight"].reshape(256, D)
WPE = W["wpe.weight"].reshape(-1, D)
B = [dict(ln1w=W[f"blocks.{l}.ln1.weight"], ln1b=W[f"blocks.{l}.ln1.bias"],
          qkv=W[f"blocks.{l}.attn.qkv.weight"].reshape(3 * D, D), proj=W[f"blocks.{l}.attn.proj.weight"].reshape(D, D),
          ln2w=W[f"blocks.{l}.ln2.weight"], ln2b=W[f"blocks.{l}.ln2.bias"],
          fc=W[f"blocks.{l}.mlp.fc.weight"].reshape(FF, D), mp=W[f"blocks.{l}.mlp.proj.weight"].reshape(D, FF)) for l in range(NL)]
LNF = (W["ln_f.weight"], W["ln_f.bias"])
PROJ_NORM = np.stack([np.linalg.norm(b["mp"], axis=0) for b in B])           # [NL, FF]
HEAD_PROJ = [b["proj"] for b in B]


def ln(x, w, b):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * w + b


def gelu(a):
    return 0.5 * a * (1 + np.tanh(GC * (a + 0.044715 * a ** 3)))


def full(win):
    """Forward over the window; keep each block's K and V (for the cached positions) and the last position's
    block inputs, gelu activations and head outputs."""
    x = WTE[np.frombuffer(win, dtype=np.uint8)] + WPE[:len(win)]
    t = len(win)
    mask = np.triu(np.full((t, t), -np.inf, dtype=np.float32), 1)
    cache, last = [], dict(xin=[], g=[], heads=[], xmid=[])
    for b in B:
        h = ln(x, b["ln1w"], b["ln1b"])
        qkv = h @ b["qkv"].T
        q, k, v = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        q = q.reshape(t, NH, HD).transpose(1, 0, 2); k = k.reshape(t, NH, HD).transpose(1, 0, 2); v = v.reshape(t, NH, HD).transpose(1, 0, 2)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(HD) + mask
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        o = (s @ v)                                                     # [NH, t, HD]
        cache.append((k, v))
        last["xin"].append(x[-1].copy())
        last["heads"].append(np.stack([o[hh, -1] @ b["proj"][:, hh * HD:(hh + 1) * HD].T for hh in range(NH)]))
        x = x + o.transpose(1, 0, 2).reshape(t, D) @ b["proj"].T
        last["xmid"].append(x[-1].copy())
        a = ln(x, b["ln2w"], b["ln2b"]) @ b["fc"].T
        g = gelu(a)
        last["g"].append(g[-1].copy())
        x = x + g @ b["mp"].T
    logits = ln(x[-1], *LNF) @ WTE.T
    return logits, cache, last


def last_pos(win, cache, keep_units=None, keep_heads=None):
    """The last position again, with only the kept units ([NL, FF] bool) and heads ([NL, NH] bool) at that position.
    Earlier positions are as in the full run (cached K and V); the last position's own K and V are recomputed."""
    x = WTE[win[-1]] + WPE[len(win) - 1]
    for l, b in enumerate(B):
        h = ln(x, b["ln1w"], b["ln1b"])
        qkv = b["qkv"] @ h
        q, k, v = qkv[:D].reshape(NH, HD), qkv[D:2 * D].reshape(NH, HD), qkv[2 * D:].reshape(NH, HD)
        K, Vv = cache[l]
        K = np.concatenate([K[:, :-1], k[:, None]], 1); Vv = np.concatenate([Vv[:, :-1], v[:, None]], 1)
        s = np.einsum("hd,htd->ht", q, K) / np.sqrt(HD)
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        o = np.einsum("ht,htd->hd", s, Vv)
        if keep_heads is not None:
            o = o * keep_heads[l][:, None]
        x = x + b["proj"] @ o.reshape(D)
        g = gelu(b["fc"] @ ln(x, b["ln2w"], b["ln2b"]))
        if keep_units is not None:
            g = g * keep_units[l]
        x = x + b["mp"] @ g
    return ln(x, *LNF) @ WTE.T


def kl(p_logits, q_logits):
    a = p_logits - p_logits.max(); b = q_logits - q_logits.max()
    la = a - np.log(np.exp(a).sum()); lb = b - np.log(np.exp(b).sum())
    return float((np.exp(la) * (la - lb)).sum())


def top_mask(score, frac):
    """Keep the top `frac` of all units by score, ranked over all blocks together."""
    n = max(1, int(round(frac * score.size)))
    idx = np.argsort(-score, axis=None)[:n]
    m = np.zeros(score.size, dtype=np.float32); m[idx] = 1
    return m.reshape(score.shape)


def windows(text, n, rng):
    st = rng.choice(len(text) - T - 2, n, replace=False)
    return [text[s:s + T] for s in st], [text[s + T] for s in st]


def main():
    fit_path, score_path, out = sys.argv[1:4]
    n, nfit, rank = int(arg("--n", 400)), int(arg("--fit", 2000)), int(arg("--rank", 32))
    rng = np.random.default_rng(20261209)
    fit_text, score_text = open(fit_path, "rb").read(), open(score_path, "rb").read()
    # gate: this forward against the engine
    gate = {}
    if "--check-engine" in sys.argv:
        e = native.Engine(); worst = 0.0
        for w in windows(score_text, 20, np.random.default_rng(7))[0]:
            e.forward(w); worst = max(worst, float(np.abs(full(w)[0] - e.logits[len(w) - 1]).max()))
            lg, cache, _ = full(w); worst = max(worst, float(np.abs(last_pos(w, cache) - lg).max()))
        gate["forward_vs_engine_maxabs"] = worst
    # the predictor, per block: normalised state entering the block -> |gelu(a)| of its MLP at that position
    Xs, Ys = [[] for _ in range(NL)], [[] for _ in range(NL)]
    for w in windows(fit_text, nfit, rng)[0]:
        _, _, L = full(w)
        for l in range(NL):
            Xs[l].append(ln(L["xin"][l], B[l]["ln1w"], B[l]["ln1b"])); Ys[l].append(np.abs(L["g"][l]))
    pred = []
    for l in range(NL):
        X = np.concatenate([np.stack(Xs[l]), np.ones((len(Xs[l]), 1), np.float32)], 1); Y = np.stack(Ys[l])
        Bols = np.linalg.lstsq(X, Y, rcond=None)[0]                              # [D+1, FF]
        U, S, Vt = np.linalg.svd(X @ Bols, full_matrices=False)                   # reduced-rank regression
        P = Vt[:rank].T @ Vt[:rank]
        pred.append(Bols @ P)                                                      # rank-r map, [D+1, FF]
    pred_params = NL * ((D + 1) * rank + rank * FF)
    # score
    rows = []
    for w, nxt in zip(*windows(score_text, n, rng)):
        lg, cache, L = full(w)
        oracle = np.stack([np.abs(L["g"][l]) for l in range(NL)]) * PROJ_NORM
        p = np.stack([np.concatenate([ln(L["xin"][l], B[l]["ln1w"], B[l]["ln1b"]), [1.0]]) @ pred[l] for l in range(NL)])
        predicted = np.clip(p, 0, None) * PROJ_NORM
        hscore = np.stack([np.linalg.norm(L["heads"][l], axis=1) for l in range(NL)])
        r = dict(units={}, heads={}, recall={})
        for f in FRACS:
            mo, mp_ = top_mask(oracle, f), top_mask(predicted, f)
            mr = top_mask(rng.random(oracle.shape), f)
            r["units"][f] = dict(oracle=kl(lg, last_pos(w, cache, keep_units=mo)),
                                 predicted=kl(lg, last_pos(w, cache, keep_units=mp_)),
                                 random=kl(lg, last_pos(w, cache, keep_units=mr)))
            r["recall"][f] = float((mo * mp_).sum() / max(1.0, mo.sum()))
        for kh in range(1, NL * NH + 1):
            mh = top_mask(hscore, kh / (NL * NH))
            r["heads"][kh] = kl(lg, last_pos(w, cache, keep_heads=mh))
        r["next_byte"] = int(nxt)
        rows.append(r)
    json.dump(dict(rows=rows, fracs=FRACS, gate=gate, rank=rank, pred_params=pred_params, n=n, nfit=nfit,
                   score_sha256=__import__("hashlib").sha256(score_text).hexdigest()), open(out, "w"))
    print("gate", gate, "rows", len(rows))


if __name__ == "__main__":
    main()
