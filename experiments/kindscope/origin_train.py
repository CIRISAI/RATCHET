#!/usr/bin/env python3
"""ORIGIN-1: train GoldWorm's architecture from scratch on the processor, under one declared source condition.

The engine is wasm/native.py's (forward and the exact reverse pass, weight gradients included); this file adds an
initialisation, AdamW and the data a condition is trained on. One model per process, one thread.

Conditions are declared in origin_sources.json: each names how windows are made (`data`) and any change to the recipe
(`init_scale`, `optimizer`). A new source theory is a new entry there; nothing here needs to change unless it asks for
a new kind of window.

Usage: python3 origin_train.py <origin_sources.json> <condition> <seed> <train_text> <outdir> [--steps N] [--gradcheck]
Writes <outdir>/<condition>.s<seed>.npz (weights) and .json (recipe, loss curve, timings).
"""
import ctypes, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "wasm"))
import native  # noqa: E402

T = 128
RECIPE = dict(steps=1500, batch=16, lr=3e-3, warmup=100, wd=0.1, beta1=0.9, beta2=0.95, clip=1.0, std=0.02)
HEAD = len(native.TENSORS) - 1          # head.weight, tied to wte (index 0)


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


class Model:
    def __init__(self):
        self.e = native.Engine()
        L = self.L = self.e.L
        L.ks_grad_ptr.restype, L.ks_grad_ptr.argtypes = ctypes.POINTER(ctypes.c_float), [ctypes.c_int32]
        L.ks_logp.restype, L.ks_logp.argtypes = ctypes.c_float, [ctypes.c_int32, ctypes.c_int32]
        n = len(native.TENSORS)
        self.w = [np.ctypeslib.as_array(L.ks_weight_ptr(i), (L.ks_weight_len(i),)) for i in range(n)]
        self.g = [np.ctypeslib.as_array(L.ks_grad_ptr(i), (L.ks_weight_len(i),)) for i in range(n)]

    def init(self, rng, std, scale=1.0):
        """GPT-2 style: matrices N(0, std), the two residual writes N(0, std / sqrt(2 * blocks)), norms 1 and 0.
        `scale` multiplies every matrix's spread (the wide-start condition)."""
        for i, name in enumerate(native.TENSORS):
            w = self.w[i]
            if name.endswith(("ln1.weight", "ln2.weight", "ln_f.weight")):
                w[:] = 1.0
            elif name.endswith(("ln1.bias", "ln2.bias", "ln_f.bias")):
                w[:] = 0.0
            else:
                s = std * scale / (np.sqrt(2 * native.NL) if name.endswith(("attn.proj.weight", "mlp.proj.weight")) else 1)
                w[:] = rng.normal(0, s, w.size).astype(np.float32)
        self.w[HEAD][:] = self.w[0]
        self.L.ks_sync(-1)

    def load(self, arrays):
        for i, a in enumerate(arrays):
            self.w[i][:] = a
        self.L.ks_sync(-1)

    def loss_grad(self, win):
        """Mean nats per byte over the window's T predictions; grads accumulate into a fresh copy."""
        self.e.forward(win[:T])
        lp = sum(float(self.L.ks_logp(p, win[p + 1])) for p in range(T))
        self.e.backward([(p, win[p + 1], 1.0 / T) for p in range(T)])   # gradient of the mean log-probability
        return -lp / T, [g.copy() for g in self.g]

    def nats(self, win):
        self.e.forward(win[:T])
        return -sum(float(self.L.ks_logp(p, win[p + 1])) for p in range(T)) / T


# ------------------------------------------------------------------ windows
class Windows:
    def __init__(self, kind, text, rng):
        self.kind, self.text, self.rng = kind, text, rng
        counts = np.bincount(np.frombuffer(text, dtype=np.uint8), minlength=256).astype(float)
        self.freq = counts / counts.sum()

    def draw(self):
        r, n = self.rng, T + 1
        if self.kind == "noise":                       # nothing to learn: every byte uniform and independent
            return bytes(r.integers(0, 256, n, dtype=np.uint8))
        if self.kind == "unigram":                     # the text's byte frequencies, nothing else
            return bytes(r.choice(256, n, p=self.freq).astype(np.uint8))
        a = int(r.integers(0, len(self.text) - 4 * n))
        win = self.text[a:a + n]
        if self.kind == "full":
            return win
        if self.kind == "byteshuf":                    # this window's bytes, in a random order
            b = np.frombuffer(win, dtype=np.uint8).copy(); r.shuffle(b); return bytes(b)
        if self.kind == "wordshuf":                    # this stretch's words, spelled right, in a random order
            words = self.text[a:a + 3 * n].split(b" ")[1:-1]
            r.shuffle(words)
            out = b" ".join(words)
            while len(out) < n:
                out += b" " + out
            return out[:n]
        raise SystemExit(f"unknown window kind {self.kind}")


def gradcheck(m, win, rng, n=12, h=1e-2):
    """Engine gradient against central differences in float32, on random weights of random tensors."""
    _, g = m.loss_grad(win)
    worst = 0.0
    for _ in range(n):
        i = int(rng.integers(0, HEAD)); j = int(rng.integers(0, m.w[i].size))
        gi = g[i][j] + (g[HEAD][j] if i == 0 else 0.0)
        old = float(m.w[i][j])
        vals = []
        for d in (h, -h):
            m.w[i][j] = old + d
            if i == 0: m.w[HEAD][j] = old + d
            m.L.ks_sync(-1); vals.append(-m.nats(win))
        m.w[i][j] = old
        if i == 0: m.w[HEAD][j] = old
        m.L.ks_sync(-1)
        fd = (vals[0] - vals[1]) / (2 * h)
        err = abs(fd - gi) / max(1e-4, abs(fd) + abs(gi))
        worst = max(worst, err)
    return worst


def main():
    src_path, cond, seed, text_path, outdir = sys.argv[1:6]
    seed = int(seed)
    S = json.load(open(src_path))
    C = {c["id"]: c for c in S["conditions"]}[cond]
    R = dict(RECIPE, **{k: v for k, v in C.get("recipe", {}).items()})
    if arg("--steps"):
        R["steps"] = int(arg("--steps"))
    rng = np.random.default_rng([seed, sum(cond.encode())])
    text = open(text_path, "rb").read()
    m = Model()
    m.init(rng, R["std"], R.get("init_scale", 1.0))
    os.makedirs(outdir, exist_ok=True)
    tag = os.path.join(outdir, f"{cond}.s{seed}")
    np.savez(tag + ".init.npz", *[w.copy() for w in m.w])
    W = Windows(C["data"], text, rng)
    log = dict(condition=cond, seed=seed, recipe=R, data=C["data"], text_sha256=__import__("hashlib").sha256(text).hexdigest())
    if "--gradcheck" in sys.argv:
        log["gradcheck_worst_rel_err"] = float(gradcheck(m, W.draw(), rng))
    mom = [np.zeros_like(w) for w in m.w[:HEAD]]
    var = [np.zeros_like(w) for w in m.w[:HEAD]]
    decay = [native.TENSORS[i].endswith("weight") and not native.TENSORS[i].endswith(("ln1.weight", "ln2.weight", "ln_f.weight")) for i in range(HEAD)]
    curve, t0 = [], time.time()
    for step in range(R["steps"]):
        tot, G = 0.0, [np.zeros_like(w) for w in m.w[:HEAD]]
        for _ in range(R["batch"]):
            l, g = m.loss_grad(W.draw())
            tot += l
            for i in range(HEAD):               # the engine's gradient is of the log-probability; descend on its negative
                G[i] -= g[i]
            G[0] -= g[HEAD]                     # the tied output table
        for i in range(HEAD):
            G[i] /= R["batch"]
        norm = float(np.sqrt(sum(float((x * x).sum()) for x in G)))
        if norm > R["clip"]:
            for x in G:
                x *= R["clip"] / norm
        lr = R["lr"] * min(1.0, (step + 1) / R["warmup"]) * 0.5 * (1 + np.cos(np.pi * step / R["steps"]))
        b1, b2 = R["beta1"], R["beta2"]
        for i in range(HEAD):
            mom[i] = b1 * mom[i] + (1 - b1) * G[i]
            var[i] = b2 * var[i] + (1 - b2) * G[i] * G[i]
            mh = mom[i] / (1 - b1 ** (step + 1)); vh = var[i] / (1 - b2 ** (step + 1))
            upd = mh / (np.sqrt(vh) + 1e-8)
            if decay[i]:
                upd = upd + R["wd"] * m.w[i]
            m.w[i] -= (lr * upd).astype(np.float32)
        m.w[HEAD][:] = m.w[0]
        m.L.ks_sync(-1)
        if step % 25 == 0 or step == R["steps"] - 1:
            curve.append([step, float(tot / R["batch"] / np.log(2)), norm])
            print(f"{cond} s{seed} step {step} {tot / R['batch'] / np.log(2):.3f} bits/byte |g| {norm:.3f} {time.time() - t0:.0f}s", flush=True)
    log.update(curve=curve, seconds=time.time() - t0)
    np.savez(tag + ".npz", *[w.copy() for w in m.w])
    json.dump(log, open(tag + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
