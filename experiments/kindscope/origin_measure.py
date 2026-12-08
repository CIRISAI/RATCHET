#!/usr/bin/env python3
"""ORIGIN-1: measure the structures of every model in a directory, on the same real windows.

Usage: python3 origin_measure.py <models_dir> <score_text> <out.json> [--n 400] [--ref vendor/goldworm-v6/model.safetensors]

Per model (<cond>.s<seed>.npz, and the untrained start <cond>.s<seed>.init.npz as condition `init`):
  w_channel, w_channel_b0, w_resid  from the weights (origin_sources.json says what each is)
  a_dim, a_top, bpb                 from the state after step 12 on N real windows (positions 63 and 127)
Between every two models: linear CKA of those states. Plus the gate quantities: a shuffled-weight null for
w_channel and a planted channel structure in a start.
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "wasm"))
import native  # noqa: E402
from origin_train import Model, T  # noqa: E402

D, FF, NL = native.D, native.FF, native.NL
IDX = {n: i for i, n in enumerate(native.TENSORS)}
STEP12 = 11                         # the state after the 12th write (attn5), as in the FOLD stakes
POS = (63, 127)


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def channel(w, l):
    fc = np.abs(w[IDX[f"blocks.{l}.mlp.fc.weight"]].reshape(FF, D))
    pr = np.abs(w[IDX[f"blocks.{l}.mlp.proj.weight"]].reshape(D, FF))
    return corr(fc.sum(1) / fc.sum(), pr.sum(0) / pr.sum())


def weights(w):
    ch = [channel(w, l) for l in range(NL)]
    wr = sum(np.abs(w[IDX[f"blocks.{l}.attn.proj.weight"]].reshape(D, D)).sum(1) + np.abs(w[IDX[f"blocks.{l}.mlp.proj.weight"]].reshape(D, FF)).sum(1) for l in range(NL))
    rd = sum(np.abs(w[IDX[f"blocks.{l}.attn.qkv.weight"]].reshape(3 * D, D) * w[IDX[f"blocks.{l}.ln1.weight"]][None]).sum(0)
             + np.abs(w[IDX[f"blocks.{l}.mlp.fc.weight"]].reshape(FF, D) * w[IDX[f"blocks.{l}.ln2.weight"]][None]).sum(0) for l in range(NL))
    return dict(w_channel=float(np.mean(ch)), w_channel_b0=ch[0], w_channel_blocks=ch, w_resid=corr(wr, rd))


def acts(m, wins):
    X, nats = [], 0.0
    for win in wins:
        m.e.forward(win[:T])
        X.append(m.e.states[STEP12, list(POS)].copy())
        nats += -sum(float(m.L.ks_logp(p, win[p + 1])) for p in range(T)) / T
    X = np.concatenate(X)
    c = X - X.mean(0)
    ev = np.clip(np.linalg.eigvalsh(c.T @ c / len(c)), 0, None)
    return X, dict(a_dim=float(ev.sum() ** 2 / (ev ** 2).sum()), a_top=float(ev.max() / ev.sum()), bpb=nats / len(wins) / np.log(2))


def cka(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    return float(np.linalg.norm(a.T @ b) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def main():
    mdir, score_path, out = sys.argv[1:4]
    n = int(arg("--n", 400))
    text = open(score_path, "rb").read()
    rng = np.random.default_rng(20261208)
    starts = rng.choice(len(text) - T - 2, n, replace=False)
    wins = [text[s:s + T + 1] for s in starts]
    files = sorted(glob.glob(os.path.join(mdir, "*.npz")))
    m = Model()
    rows, states = {}, {}
    for f in files:
        base = os.path.basename(f)[:-4]
        cond, rest = base.split(".s", 1)
        seed = rest.split(".")[0]
        name = f"init.s{seed}.{cond}" if rest.endswith(".init") else f"{cond}.s{seed}"
        z = np.load(f)
        w = [z[f"arr_{i}"] for i in range(len(z.files))]
        m.load(w)
        X, a = acts(m, wins)
        rows[name] = dict(condition="init" if rest.endswith(".init") else cond, seed=int(seed), trained_as=cond, **weights(w), **a)
        lg = f[:-4] + ".json"
        if not rest.endswith(".init") and os.path.exists(lg):
            L = json.load(open(lg))
            rows[name].update(gradcheck=L.get("gradcheck_worst_rel_err", 1.0), steps=L["recipe"]["steps"], seconds=L["seconds"])
        states[name] = X
        print(name, {k: round(v, 3) for k, v in rows[name].items() if isinstance(v, float)}, flush=True)
    ref = arg("--ref")
    if ref:
        t = native.read_safetensors(ref)
        w = [t[nm] if nm in t else t["wte.weight"] for nm in native.TENSORS]
        m.load(w)
        X, a = acts(m, wins)
        rows["goldworm"] = dict(condition="reference", seed=0, trained_as="published", **weights(w), **a)
        states["goldworm"] = X
    names = sorted(states)
    sim = {a: {b: cka(states[a], states[b]) for b in names} for a in names}
    # gates: shuffled-weight null and a plant, on the first start found
    init = next(f for f in files if f.endswith(".init.npz"))
    z = np.load(init); w0 = [z[f"arr_{i}"].copy() for i in range(len(z.files))]
    null = []
    for _ in range(200):
        l = int(rng.integers(0, NL))
        w1 = [x.copy() for x in w0]
        for nm in (f"blocks.{l}.mlp.fc.weight", f"blocks.{l}.mlp.proj.weight"):
            w1[IDX[nm]] = rng.permutation(w1[IDX[nm]])
        null.append(abs(channel(w1, l)))
    plant = [x.copy() for x in w0]
    for l in range(NL):
        u = rng.choice(FF, FF // 10, replace=False)
        fc = plant[IDX[f"blocks.{l}.mlp.fc.weight"]].reshape(FF, D); fc[u] *= 3
        pr = plant[IDX[f"blocks.{l}.mlp.proj.weight"]].reshape(D, FF); pr[:, u] *= 3
    gates = dict(null_p95=float(np.percentile(null, 95)), plant_w_channel=weights(plant)["w_channel"],
                 n_windows=n, score_sha256=__import__("hashlib").sha256(text).hexdigest())
    json.dump(dict(models=rows, cka=sim, gates=gates), open(out, "w"), indent=1)
    print("gates", gates)


if __name__ == "__main__":
    main()
