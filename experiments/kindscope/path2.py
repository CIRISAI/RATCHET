#!/usr/bin/env python3
"""PATH-2: PATH-1 on Qwen3.5-0.8B. How narrow is the path one token takes, and can it be predicted before it is computed?

A window of W tokens; its last position is the token being produced (what a phone computes per token; earlier
positions are cached: the linear layers' conv and recurrent states, the full layers' keys and values). A path is the
set of MLP hidden units (24 x 3584) and heads (18 x 16 linear-attention heads, 6 x 8 full-attention heads) kept at that
position; the rest are zeroed there. Its cost is KL(full || path) over the next token.

  oracle units    ranked by |silu(g_n) u_n| * ||W_down[:, n]|| in the full run, over all layers together
  random units    the same number drawn at random
  predicted units per layer, a rank-r linear map from the normalised state ENTERING the layer (before any of its
                  weights are read) to |silu(g) u|, fitted by reduced-rank least squares on every position of the FIT
                  windows; ranked by its output (clipped at 0) * ||W_down[:, n]||
  oracle heads    ranked by the norm of what each head writes at that position (all MLP units kept)

Usage: python3 path2.py <model_dir> <fit_text> <score_text> <out.json> [--n 200] [--fit 200] [--rank 32] [--win 64]
                        [--ref <cal-q1-reference dir>]
"""
import hashlib, json, os, sys
import numpy as np
from tokenizers import Tokenizer

D, NL, FF, V = 1024, 24, 3584, 248320
NH, NKV, HD, ROT = 8, 2, 256, 64
LH, LK, LV = 16, 128, 128
KEY, VAL = LH * LK, LH * LV
CONVD = 2 * KEY + VAL
EPS = 1e-6
FRACS = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
NHEADS = 18 * LH + 6 * NH


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def is_full(l):
    return l % 4 == 3


def load(path):
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n = int.from_bytes(raw[:8].tobytes(), "little"); head = json.loads(raw[8:8 + n].tobytes()); base = 8 + n
    out = {}
    for k, t in head.items():
        if not k.startswith("model.language_model."):
            continue
        a, b = t["data_offsets"]; buf = raw[base + a:base + b]
        if t["dtype"] == "BF16":
            x = np.empty((b - a) // 2, np.float32)
            x.view(np.uint32)[:] = buf.view(np.uint16).astype(np.uint32) << 16
        else:
            x = buf.view(np.float32).copy()
        out[k[len("model.language_model."):]] = x.reshape(t["shape"])
    return out


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def norm1p(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * (1 + w)


def l2n(x):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)


class Q:
    def __init__(self, mdir):
        self.w = load(os.path.join(mdir, "model.safetensors-00001-of-00001.safetensors"))
        self.emb = self.w["embed_tokens.weight"]
        self.down_norm = np.stack([np.linalg.norm(self.w[f"layers.{l}.mlp.down_proj.weight"], axis=0) for l in range(NL)])
        inv = (1.0 / (np.float32(1e7) ** (np.arange(0, ROT, 2, dtype=np.float32) / np.float32(ROT)))).astype(np.float32)
        self.inv = inv

    def L(self, l, n):
        return self.w[f"layers.{l}.{n}"]

    def rope(self, x, pos):
        """x [..., T, HD], pos [T]"""
        f = pos[:, None].astype(np.float32) * self.inv[None]
        e = np.concatenate([f, f], -1); c, s = np.cos(e), np.sin(e)
        r, rest = x[..., :ROT], x[..., ROT:]
        rh = np.concatenate([-r[..., ROT // 2:], r[..., :ROT // 2]], -1)
        return np.concatenate([r * c + rh * s, rest], -1)

    # ---------- the full pass over a window (batched), keeping the caches for the last position ----------
    def prefill(self, ids, keep=False):
        T = len(ids)
        h = self.emb[ids].copy()
        cache, rows = [], dict(x=[], act=[])
        for l in range(NL):
            x = norm1p(h, self.L(l, "input_layernorm.weight"))
            if keep:
                rows["x"].append(x)
            if is_full(l):
                a, c = self.full_seq(l, x)
            else:
                a, c = self.lin_seq(l, x)
            cache.append(c); h = h + a
            x2 = norm1p(h, self.L(l, "post_attention_layernorm.weight"))
            act = silu(x2 @ self.L(l, "mlp.gate_proj.weight").T) * (x2 @ self.L(l, "mlp.up_proj.weight").T)
            if keep:
                rows["act"].append(act)
            h = h + act @ self.L(l, "mlp.down_proj.weight").T
        logits = norm1p(h, self.w["norm.weight"]) @ self.emb.T
        return logits, cache, rows

    def lin_seq(self, l, x):
        T = x.shape[0]; p = lambda n: self.L(l, "linear_attn." + n)
        qkv = x @ p("in_proj_qkv.weight").T; z = x @ p("in_proj_z.weight").T
        b = x @ p("in_proj_b.weight").T; a = x @ p("in_proj_a.weight").T
        cw = p("conv1d.weight")[:, 0, :]                                   # [CONVD, 4]
        pad = np.concatenate([np.zeros((3, CONVD), np.float32), qkv], 0)
        mixed = silu(sum(cw[:, j] * pad[j:j + T] for j in range(4)))
        q = l2n(mixed[:, :KEY].reshape(T, LH, LK)) / np.sqrt(LK)
        k = l2n(mixed[:, KEY:2 * KEY].reshape(T, LH, LK)); v = mixed[:, 2 * KEY:].reshape(T, LH, LV)
        beta = sigmoid(b); g = -np.exp(p("A_log")) * softplus(a + p("dt_bias"))
        S = np.zeros((LH, LK, LV), np.float32); out = np.zeros((T, LH, LV), np.float32); Sprev = S
        for t in range(T):
            Sprev = S
            S = S * np.exp(g[t])[:, None, None]
            mem = np.einsum("hkv,hk->hv", S, k[t])
            S = S + k[t][:, :, None] * ((v[t] - mem) * beta[t][:, None])[:, None, :]
            out[t] = np.einsum("hkv,hk->hv", S, q[t])
        o = self.gated(l, out, z.reshape(T, LH, LV))
        cache = dict(conv=pad[T - 1:T + 2].copy(), S=Sprev)               # the 3 inputs before the last, the state before it
        return o @ p("out_proj.weight").T, cache

    def gated(self, l, out, z):
        w = self.L(l, "linear_attn.norm.weight")
        n = out / np.sqrt((out * out).mean(-1, keepdims=True) + EPS) * w * silu(z)
        return n.reshape(*out.shape[:-2], VAL)

    def full_seq(self, l, x):
        T = x.shape[0]; p = lambda n: self.L(l, "self_attn." + n)
        qg = (x @ p("q_proj.weight").T).reshape(T, NH, 2 * HD)
        q, gate = qg[..., :HD], qg[..., HD:]
        k = (x @ p("k_proj.weight").T).reshape(T, NKV, HD); v = (x @ p("v_proj.weight").T).reshape(T, NKV, HD)
        pos = np.arange(T)
        q = self.rope(norm1p(q, p("q_norm.weight")).transpose(1, 0, 2), pos)       # [NH, T, HD]
        k = self.rope(norm1p(k, p("k_norm.weight")).transpose(1, 0, 2), pos)       # [NKV, T, HD]
        v = v.transpose(1, 0, 2)
        kr, vr = np.repeat(k, NH // NKV, 0), np.repeat(v, NH // NKV, 0)
        s = q @ kr.transpose(0, 2, 1) / np.sqrt(HD) + np.triu(np.full((T, T), -np.inf, np.float32), 1)
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        o = (s @ vr).transpose(1, 0, 2) * sigmoid(gate)                           # [T, NH, HD]
        return o.reshape(T, NH * HD) @ p("o_proj.weight").T, dict(k=k[:, :-1], v=v[:, :-1])

    # ---------- the last position again, from the caches, with a path ----------
    def last(self, tok, pos, cache, units=None, heads=None, collect=False):
        """units: [NL, FF] 0/1; heads: [NHEADS] 0/1 in layer order (16 per linear layer, 8 per full layer)."""
        h = self.emb[tok].copy(); hi = 0; got = dict(xin=[], act=[], heads=[])
        for l in range(NL):
            x = norm1p(h, self.L(l, "input_layernorm.weight"))
            got["xin"].append(x)
            c = cache[l]
            if is_full(l):
                p = lambda n: self.L(l, "self_attn." + n)
                qg = (p("q_proj.weight") @ x).reshape(NH, 2 * HD); q, gate = qg[:, :HD], qg[:, HD:]
                k = (p("k_proj.weight") @ x).reshape(NKV, 1, HD); v = (p("v_proj.weight") @ x).reshape(NKV, 1, HD)
                P = np.array([pos])
                q = self.rope(norm1p(q, p("q_norm.weight"))[:, None], P)[:, 0]
                k = self.rope(norm1p(k, p("k_norm.weight")), P)
                K = np.concatenate([c["k"], k], 1); Vv = np.concatenate([c["v"], v], 1)
                K, Vv = np.repeat(K, NH // NKV, 0), np.repeat(Vv, NH // NKV, 0)
                s = np.einsum("hd,htd->ht", q, K) / np.sqrt(HD)
                s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
                o = np.einsum("ht,htd->hd", s, Vv) * sigmoid(gate)               # [NH, HD]
                Wo = p("o_proj.weight"); nh, hd = NH, HD
            else:
                p = lambda n: self.L(l, "linear_attn." + n)
                qkv = p("in_proj_qkv.weight") @ x; z = p("in_proj_z.weight") @ x
                b = p("in_proj_b.weight") @ x; a = p("in_proj_a.weight") @ x
                cw = p("conv1d.weight")[:, 0, :]
                mixed = silu((cw[:, :3] * c["conv"].T).sum(1) + cw[:, 3] * qkv)
                q = l2n(mixed[:KEY].reshape(LH, LK)) / np.sqrt(LK)
                k = l2n(mixed[KEY:2 * KEY].reshape(LH, LK)); v = mixed[2 * KEY:].reshape(LH, LV)
                beta = sigmoid(b); g = -np.exp(p("A_log")) * softplus(a + p("dt_bias"))
                S = c["S"] * np.exp(g)[:, None, None]
                mem = np.einsum("hkv,hk->hv", S, k)
                S = S + k[:, :, None] * ((v - mem) * beta[:, None])[:, None, :]
                out = np.einsum("hkv,hk->hv", S, q)
                o = self.gated(l, out[None], z.reshape(1, LH, LV))[0].reshape(LH, LV)
                Wo = p("out_proj.weight"); nh, hd = LH, LV
            if collect:
                got["heads"].append(np.array([np.linalg.norm(Wo[:, i * hd:(i + 1) * hd] @ o[i]) for i in range(nh)]))
            if heads is not None:
                o = o * heads[hi:hi + nh, None]
            hi += nh
            h = h + Wo @ o.reshape(-1)
            x2 = norm1p(h, self.L(l, "post_attention_layernorm.weight"))
            act = silu(self.L(l, "mlp.gate_proj.weight") @ x2) * (self.L(l, "mlp.up_proj.weight") @ x2)
            got["act"].append(act)
            if units is not None:
                act = act * units[l]
            h = h + self.L(l, "mlp.down_proj.weight") @ act
        return self.emb @ norm1p(h, self.w["norm.weight"]), got


def kl(p, q):
    a = p - p.max(); b = q - q.max()
    la = a - np.log(np.exp(a.astype(np.float64)).sum()); lb = b - np.log(np.exp(b.astype(np.float64)).sum())
    return float((np.exp(la) * (la - lb)).sum())


def top_mask(score, frac):
    n = max(1, int(round(frac * score.size)))
    m = np.zeros(score.size, np.float32); m[np.argsort(-score, axis=None)[:n]] = 1
    return m.reshape(score.shape)


def windows(ids, n, W, rng):
    st = rng.choice(len(ids) - W - 2, n, replace=False)
    return [ids[s:s + W] for s in st]


def main():
    mdir, fit_path, score_path, out = sys.argv[1:5]
    n, nfit, rank, W = int(arg("--n", 200)), int(arg("--fit", 200)), int(arg("--rank", 32)), int(arg("--win", 64))
    rng = np.random.default_rng(20261210)
    tok = Tokenizer.from_file(os.path.join(mdir, "tokenizer.json"))
    m = Q(mdir)
    gate = {}
    ref = arg("--ref")
    if ref:   # G1: the batched pass against the calibrated reference; its last-position recomputation against itself
        worst, last_worst, top = 0.0, 0.0, True
        for name in [k for k in json.load(open(os.path.join(ref, "index.json"))) if not k.startswith("_")]:
            ids = np.load(os.path.join(ref, name + ".ids.npy")).astype(np.int64)
            rl = np.load(os.path.join(ref, name + ".logits.npy")).reshape(len(ids), V)
            lg, cache, _ = m.prefill(ids)
            worst = max(worst, float(np.abs(lg - rl).max())); top &= bool((lg.argmax(-1) == rl.argmax(-1)).all())
            ll, _ = m.last(ids[-1], len(ids) - 1, cache)
            last_worst = max(last_worst, float(np.abs(ll - lg[-1]).max()))
        gate.update(reference_logit_maxabs=worst, reference_top1_all=top, last_vs_full_maxabs=last_worst)
        print("gate", gate, flush=True)
    fit_ids = np.array(tok.encode(open(fit_path, "rb").read()[:4_000_000].decode("utf-8", "ignore")).ids)
    score_text = open(score_path, "rb").read()
    score_ids = np.array(tok.encode(score_text.decode("utf-8", "ignore")).ids)
    # the predictor: normal equations per layer over every position of the FIT windows
    XtX = [np.zeros((D + 1, D + 1)) for _ in range(NL)]; XtY = [np.zeros((D + 1, FF)) for _ in range(NL)]
    for w in windows(fit_ids, nfit, W, rng):
        _, _, rows = m.prefill(w, keep=True)
        for l in range(NL):
            X = np.concatenate([rows["x"][l], np.ones((len(w), 1), np.float32)], 1).astype(np.float64)
            XtX[l] += X.T @ X; XtY[l] += X.T @ np.abs(rows["act"][l]).astype(np.float64)
    pred = []
    for l in range(NL):
        Bo = np.linalg.solve(XtX[l] + 1e-6 * np.eye(D + 1), XtY[l])
        ev, evec = np.linalg.eigh(Bo.T @ XtX[l] @ Bo)                       # fitted values' right singular vectors
        Vr = evec[:, ::-1][:, :rank]
        pred.append((Bo @ Vr @ Vr.T).astype(np.float32))
    pred_params = NL * ((D + 1) * rank + rank * FF)
    print("predictor fitted", flush=True)
    rows = []
    for w in windows(score_ids, n, W, rng):
        _, cache, _ = m.prefill(w)          # its caches are the state the last position is computed from
        full_lg, got = m.last(w[-1], W - 1, cache, collect=True)
        oracle = np.stack([np.abs(a) for a in got["act"]]) * m.down_norm
        pr = np.stack([np.concatenate([got["xin"][l], [1.0]]) @ pred[l] for l in range(NL)])
        predicted = np.clip(pr, 0, None) * m.down_norm
        hscore = np.concatenate(got["heads"])
        r = dict(units={}, heads={}, recall={})
        for f in FRACS:
            mo, mp_, mr = top_mask(oracle, f), top_mask(predicted, f), top_mask(rng.random(oracle.shape), f)
            r["units"][f] = {k: kl(full_lg, m.last(w[-1], W - 1, cache, units=mk)[0]) for k, mk in
                             (("oracle", mo), ("predicted", mp_), ("random", mr))}
            r["recall"][f] = float((mo * mp_).sum() / max(1.0, mo.sum()))
            r["heads"][f] = kl(full_lg, m.last(w[-1], W - 1, cache, heads=top_mask(hscore, f))[0])
        rows.append(r)
        print(len(rows), {f: round(r["units"][f]["oracle"], 4) for f in (0.05, 0.2)}, flush=True)
    json.dump(dict(rows=rows, fracs=FRACS, gate=gate, rank=rank, pred_params=pred_params, n=n, nfit=nfit, win=W,
                   score_sha256=hashlib.sha256(score_text).hexdigest()), open(out, "w"))


if __name__ == "__main__":
    main()
