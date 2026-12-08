"""Reference values for the engine's parity check: an independent forward pass in NumPy float64, written from the
tensor layout, and central finite differences for the gradients. No GPU and no PyTorch.
Usage: python3 ref.py <model.safetensors> <out.json>"""
import json, math, sys
import numpy as np
from safetensors.numpy import load_file
D, NH, HD = 192, 4, 48
SD = {k: v.astype(np.float64) for k, v in load_file(sys.argv[1]).items()}
IDS = ["wte.weight", "wpe.weight"] + [f"blocks.{i}.{n}" for i in range(6) for n in
       ("ln1.weight", "ln1.bias", "attn.qkv.weight", "attn.proj.weight", "ln2.weight", "ln2.bias", "mlp.fc.weight", "mlp.proj.weight")] + \
      ["ln_f.weight", "ln_f.bias", "head.weight"]

def ln(x, w, b):
    mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b

def gelu(a):
    return 0.5 * a * (1 + np.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a ** 3)))

def fwd(sd, tok, ops=(), vecs=None, bump=None):
    """bump: (site, pos, vector) added to that write after its ops (for the finite differences)."""
    T = len(tok)
    def sel(pos):
        m = np.zeros((T, 1)); m[(slice(None) if pos < 0 else slice(pos, pos + 1))] = 1; return m
    def close(site, x, y):
        for (s, pos, kind, head, alpha, v) in ops:
            if s != site: continue
            m = sel(pos)
            if kind == 0: y = y * (1 - m)
            elif kind == 1: y = y + m * alpha * vecs[v]
            elif kind == 2: y = y * (1 - m) + m * vecs[v]
            elif kind == 5: y = y * (1 - m) + m * alpha * y
        xn = x + y
        for (s, pos, kind, head, alpha, v) in ops:
            if s != site or kind not in (3, 6): continue
            m = sel(pos); d = vecs[v]; c = (xn @ d)[:, None] * d
            xn = xn * (1 - m) + m * (xn - c if kind == 3 else alpha * xn + (1 - alpha) * c)
        if bump is not None and bump[0] == site:
            xn = xn.copy(); xn[bump[1]] += bump[2]
        return xn, xn - x
    writes = []
    x, w = close(0, np.zeros((T, D)), sd["wte.weight"][tok] + sd["wpe.weight"][:T]); writes.append(w)
    mask = np.tril(np.ones((T, T), dtype=bool))
    for i in range(6):
        h = ln(x, sd[f"blocks.{i}.ln1.weight"], sd[f"blocks.{i}.ln1.bias"])
        qkv = h @ sd[f"blocks.{i}.attn.qkv.weight"].T
        q, k, v = (qkv[:, j * D:(j + 1) * D].reshape(T, NH, HD).transpose(1, 0, 2) for j in range(3))
        z = (q @ k.transpose(0, 2, 1)) / math.sqrt(HD)
        z = np.where(mask, z, -np.inf); z = z - z.max(-1, keepdims=True); a = np.exp(z); a = a / a.sum(-1, keepdims=True)
        o = (a @ v).transpose(1, 0, 2).reshape(T, D)
        for (s, pos, kind, head, alpha, vv) in ops:
            if s == 1 + 2 * i and kind == 4:
                o = o.copy(); o[(slice(None) if pos < 0 else slice(pos, pos + 1)), head * HD:(head + 1) * HD] = 0
        x, w = close(1 + 2 * i, x, o @ sd[f"blocks.{i}.attn.proj.weight"].T); writes.append(w)
        h = ln(x, sd[f"blocks.{i}.ln2.weight"], sd[f"blocks.{i}.ln2.bias"])
        x, w = close(2 + 2 * i, x, gelu(h @ sd[f"blocks.{i}.mlp.fc.weight"].T) @ sd[f"blocks.{i}.mlp.proj.weight"].T); writes.append(w)
    return ln(x, sd["ln_f.weight"], sd["ln_f.bias"]) @ sd["head.weight"].T, writes

def logsm(l):
    l = l - l.max(); return l - math.log(np.exp(l).sum())

def objective(sd, tok, ops, vecs, tg, bump=None):
    logits, _ = fwd(sd, tok, ops, vecs, bump)
    return sum(co * logsm(logits[p])[b] for p, b, co in tg)

def direction(n, seed):
    """A fixed pseudo-random direction both sides can rebuild: sin of an index ramp."""
    i = np.arange(n, dtype=np.float64)
    return np.sin(i * 12.9898 + seed * 78.233) * 0.5 + np.cos(i * 0.618 + seed)

texts = ["Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine.",
         "The dogs were happy. The big red ball was in the garden, and Tom wanted to play with it all day long. " * 2,
         "<|endoftext|>\n\nOne day, a kind old man found a pretty"]
vecs = [direction(D, s) for s in (1, 2, 3)]
vecs = [v / np.linalg.norm(v) for v in vecs]
cases = [dict(text=0, ops=[]), dict(text=1, ops=[]), dict(text=2, ops=[]),
         dict(text=0, ops=[[2, 10, 0, 0, 0.0, 0]]), dict(text=0, ops=[[6, -1, 1, 0, 1.5, 1]]),
         dict(text=0, ops=[[2, 12, 2, 0, 0.0, 2]]), dict(text=0, ops=[[4, -1, 3, 0, 0.0, 0]]),
         dict(text=0, ops=[[4, -1, 6, 0, 0.25, 1]]), dict(text=0, ops=[[1, -1, 4, 3, 0.0, 0]]),
         dict(text=2, ops=[[8, 20, 5, 0, 0.5, 0], [10, -1, 6, 0, 0.0, 2], [3, 5, 4, 1, 0.0, 0]])]
out = dict(cases=[])
EPS = 1e-4
for ci, c in enumerate(cases):
    tok = np.array(list(texts[c["text"]].encode())[:256]); T = len(tok)
    ops = [tuple(o) for o in c["ops"]]
    tg = [(T - 1, ord(" "), 1.0), (T // 2, ord("e"), -0.5), (T - 1, ord("a"), 0.25)]
    logits, writes = fwd(SD, tok, ops, vecs)
    fd_w = []
    for site in range(13):
        for pos in (T - 1, T // 2, 3):
            u = direction(D, 100 + site + pos)
            f = (objective(SD, tok, ops, vecs, tg, (site, pos, EPS * u)) - objective(SD, tok, ops, vecs, tg, (site, pos, -EPS * u))) / (2 * EPS)
            fd_w.append([site, pos, f])
    fd_p = []
    for tid in ([0, 1, 4, 5, 8, 9, 28, 31, 48, 49, 50, 51, 52] if ci in (0, 9) else [8, 29]):
        name = IDS[tid]; dW = direction(SD[name].size, 7 + tid).reshape(SD[name].shape)
        sp = dict(SD); sm = dict(SD); sp[name] = SD[name] + EPS * dW; sm[name] = SD[name] - EPS * dW
        fd_p.append([tid, (objective(sp, tok, ops, vecs, tg) - objective(sm, tok, ops, vecs, tg)) / (2 * EPS)])
    out["cases"].append(dict(tokens=tok.tolist(), ops=c["ops"], targets=tg, obj=float(objective(SD, tok, ops, vecs, tg)),
                             logits_last=logits[-1].tolist(), logits_mid=logits[T // 2].tolist(),
                             write_last=[w[-1].tolist() for w in writes], fd_write=fd_w, fd_weight=fd_p))
    print("case", ci, "T", T, flush=True)
json.dump(out, open(sys.argv[2], "w"))
