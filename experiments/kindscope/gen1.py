#!/usr/bin/env python3
"""GEN-1: does generating a block's MLP live, from the token's state and a small core, beat a static core of the same
bytes? And does filling skipped units with their mean narrow the path? GoldWorm v6, processor only.

The object, per block (OBJECT_DESIGN.md 6.2), on x = the block's normalised MLP input:
    u = U^T x  (q)        s  = 1 + S x  (q)       h = u * s
    a = gelu(Z h)  (768 units, each unit n has a code z_n in R^q)
    c = Y^T a  (q)        s' = 1 + S' x (q)       out = V (c * s')
LIVE trains U, Z, Y, V, S, S'. STATIC holds S = S' = 0 (a rank-q coded MLP). Both start from the true weights' SVD and
are fitted by least squares on the block's true MLP output over every position of FIT windows (block by block, with
the rest of the model as it is; no whole-model fine-tune).

Usage: python3 gen1.py <fit_text> <score_text> <out.json> [--n 400] [--fitwin 300] [--steps 3000] [--gradcheck]
"""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path1 as P  # noqa: E402  (GoldWorm's weights and forward, checked against the engine there)
from path1 import B, NL, D, FF, NH, HD, ln, gelu, kl, windows, top_mask, WTE, WPE, LNF  # noqa: E402

QS = (16, 32, 64)
STATIC_Q = {16: 19, 32: 38, 64: 77}
TRACE_ATOMS = 192                       # atoms per side per block for the traced object    # equal bytes: live adds 2*q*D for S, S'; static per q costs 2*D + 2*FF
FRACS = P.FRACS
EPS = 0.01
GC = np.float32(0.7978845608028654)


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def gelu_d(a):
    t = np.tanh(GC * (a + 0.044715 * a ** 3))
    return 0.5 * (1 + t) + 0.5 * a * (1 - t * t) * GC * (1 + 3 * 0.044715 * a * a)


def full_rows(win):
    """Every position: each block's normalised MLP input and its gelu activations."""
    x = WTE[np.frombuffer(win, dtype=np.uint8)] + WPE[:len(win)]
    t = len(win); mask = np.triu(np.full((t, t), -np.inf, dtype=np.float32), 1)
    xs, gs = [], []
    for b in B:
        h = ln(x, b["ln1w"], b["ln1b"]); qkv = h @ b["qkv"].T
        q, k, v = (qkv[:, i * D:(i + 1) * D].reshape(t, NH, HD).transpose(1, 0, 2) for i in range(3))
        s = q @ k.transpose(0, 2, 1) / np.sqrt(HD) + mask
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        x = x + (s @ v).transpose(1, 0, 2).reshape(t, D) @ b["proj"].T
        xh = ln(x, b["ln2w"], b["ln2b"]); g = gelu(xh @ b["fc"].T)
        xs.append(xh); gs.append(g)
        x = x + g @ b["mp"].T
    return xs, gs


M64 = (1 << 64) - 1


def splitmix(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def trace_rule(l, side, atoms):
    """Unit n's code on `side` (0: z, 1: y) of block l is sum_j sign_j(n) * atom[idx_j(n)], j = 0..3, a pure function
    of (l, side, n, j): nothing about a unit is stored."""
    idx = np.zeros((FF, 4), np.int64); sg = np.zeros((FF, 4), np.float32)
    for n in range(FF):
        for j in range(4):
            h = splitmix((l << 40) | (side << 32) | (n << 8) | j)
            idx[n, j] = h % atoms; sg[n, j] = 1.0 if (h >> 63) == 0 else -1.0
    return idx, sg


class Obj:
    def __init__(self, l, q, live, atoms=0):
        Uf, Sf, Vft = np.linalg.svd(B[l]["fc"], full_matrices=False)          # fc [FF, D] ~ Z U^T
        Up, Sp, Vpt = np.linalg.svd(B[l]["mp"], full_matrices=False)          # mp [D, FF] ~ V Y^T
        self.p = dict(U=Vft[:q].T.copy(), Z=(Uf[:, :q] * Sf[:q]).copy(), V=(Up[:, :q] * Sp[:q]).copy(), Y=Vpt[:q].T.copy(),
                      S=np.zeros((q, D), np.float32), S2=np.zeros((q, D), np.float32))
        self.p = {k: v.astype(np.float32) for k, v in self.p.items()}
        self.live, self.q, self.atoms = live, q, atoms
        if atoms:   # traced: the unit codes are generated from atom pools by the trace rule
            self.rule = [trace_rule(l, side, atoms) for side in (0, 1)]
            for side, k, ak in ((0, "Z", "Az"), (1, "Y", "Ay")):
                idx, sg = self.rule[side]; H = np.zeros((FF, atoms), np.float64)
                for j in range(4):
                    np.add.at(H, (np.arange(FF), idx[:, j]), sg[:, j])
                self.p[ak] = np.linalg.lstsq(H, self.p.pop(k).astype(np.float64), rcond=None)[0].astype(np.float32)

    def codes(self):
        if not self.atoms:
            return self.p["Z"], self.p["Y"]
        out = []
        for side, ak in ((0, "Az"), (1, "Ay")):
            idx, sg = self.rule[side]; A = self.p[ak]
            c = sg[:, 0, None] * A[idx[:, 0]]
            for j in range(1, 4):
                c = c + sg[:, j, None] * A[idx[:, j]]
            out.append(c)
        return out

    def fwd(self, x, sx=None, unit_mask=None, perm=None):
        p = self.p; sx = x if sx is None else sx
        Z, Y = self.codes()
        if perm is not None:
            Z, Y = Z[perm[0]], Y[perm[1]]
        u = x @ p["U"]; s = 1 + sx @ p["S"].T; h = u * s
        pre = h @ Z.T; a = gelu(pre)
        if unit_mask is not None:
            a = a * unit_mask
        c = a @ Y; s2 = 1 + sx @ p["S2"].T; e = c * s2
        return e @ p["V"].T, dict(u=u, s=s, h=h, pre=pre, a=a, c=c, s2=s2, e=e)

    def loss_grad(self, x, t):
        out, k = self.fwd(x); p = dict(self.p); n = len(x)
        p["Z"], p["Y"] = self.codes()
        r = out - t; L = float((r * r).sum() / n); do = 2 * r / n
        g = {}
        g["V"] = do.T @ k["e"]; de = do @ p["V"]
        dc = de * k["s2"]; g["S2"] = (de * k["c"]).T @ x
        g["Y"] = k["a"].T @ dc; da = dc @ p["Y"].T
        dpre = da * gelu_d(k["pre"]); g["Z"] = dpre.T @ k["h"]; dh = dpre @ p["Z"]
        g["U"] = x.T @ (dh * k["s"]); g["S"] = (dh * k["u"]).T @ x
        if not self.live:
            g["S"][:] = 0; g["S2"][:] = 0
        if self.atoms:
            for side, k, ak in ((0, "Z", "Az"), (1, "Y", "Ay")):
                idx, sg = self.rule[side]; ga = np.zeros_like(self.p[ak]); gz = g.pop(k)
                for j in range(4):
                    np.add.at(ga, idx[:, j], sg[:, j, None] * gz)
                g[ak] = ga
        return L, g


def gradcheck(rng):
    return max(gradcheck1(rng, 0), gradcheck1(rng, 16))


def gradcheck1(rng, atoms):
    o = Obj(0, 8, True, atoms)
    for k in ("S", "S2"):
        o.p[k] = (rng.standard_normal(o.p[k].shape) * 0.05).astype(np.float32)
    o.p = {k: v.astype(np.float64) for k, v in o.p.items()}
    x = rng.standard_normal((5, D)); t = rng.standard_normal((5, D))
    _, g = o.loss_grad(x, t); worst = 0.0
    for k in o.p:
        for _ in range(4):
            i = tuple(rng.integers(0, s) for s in o.p[k].shape); e = 1e-6
            o.p[k][i] += e; lp = o.loss_grad(x, t)[0]; o.p[k][i] -= 2 * e; lm = o.loss_grad(x, t)[0]; o.p[k][i] += e
            num = (lp - lm) / (2 * e); worst = max(worst, abs(num - g[k][i]) / max(1e-8, abs(num) + abs(g[k][i])))
    return worst


def train(o, X, T, steps, rng, lr=1e-3):
    m = {k: np.zeros_like(v) for k, v in o.p.items()}; v2 = {k: np.zeros_like(v) for k, v in o.p.items()}
    for it in range(1, steps + 1):
        idx = rng.integers(0, len(X), 1024)
        L, g = o.loss_grad(X[idx], T[idx])
        a = lr * min(1.0, it / 100) * 0.5 * (1 + np.cos(np.pi * it / steps))
        for k in o.p:
            if not o.live and k in ("S", "S2"):
                continue
            m[k] = 0.9 * m[k] + 0.1 * g[k]; v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
            o.p[k] -= (a * (m[k] / (1 - 0.9 ** it)) / (np.sqrt(v2[k] / (1 - 0.999 ** it)) + 1e-8)).astype(np.float32)
    idx = rng.integers(0, len(X), 8192)
    return float(((o.fwd(X[idx])[0] - T[idx]) ** 2).sum(1).mean() / (T[idx] ** 2).sum(1).mean())


def last_pos(win, cache, mlp, xs_other=None):
    """The last position from the cache, each block's MLP output given by mlp(l, xh, xs_other_l)."""
    x = WTE[win[-1]] + WPE[len(win) - 1]; got = []
    for l, b in enumerate(B):
        h = ln(x, b["ln1w"], b["ln1b"]); qkv = b["qkv"] @ h
        q, k, v = qkv[:D].reshape(NH, HD), qkv[D:2 * D].reshape(NH, HD), qkv[2 * D:].reshape(NH, HD)
        K, Vv = cache[l]
        K = np.concatenate([K[:, :-1], k[:, None]], 1); Vv = np.concatenate([Vv[:, :-1], v[:, None]], 1)
        s = np.einsum("hd,htd->ht", q, K) / np.sqrt(HD); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        x = x + b["proj"] @ np.einsum("ht,htd->hd", s, Vv).reshape(D)
        xh = ln(x, b["ln2w"], b["ln2b"]); got.append(xh)
        x = x + mlp(l, xh, None if xs_other is None else xs_other[l])
    return ln(x, *LNF) @ WTE.T, got


def main():
    fit_path, score_path, out = sys.argv[1:4]
    n, nfw, steps = int(arg("--n", 400)), int(arg("--fitwin", 300)), int(arg("--steps", 3000))
    rng = np.random.default_rng(20261211)
    fit_text, score_text = open(fit_path, "rb").read(), open(score_path, "rb").read()
    res = dict(gate={})
    if "--gradcheck" in sys.argv:
        res["gate"]["gradcheck_worst_rel"] = gradcheck(np.random.default_rng(3))
    # FIT rows, every position
    XS, GS = [[] for _ in range(NL)], [[] for _ in range(NL)]
    for w in windows(fit_text, nfw, rng)[0]:
        xs, gs = full_rows(w)
        for l in range(NL):
            XS[l].append(xs[l]); GS[l].append(gs[l])
    XS = [np.concatenate(v) for v in XS]; GS = [np.concatenate(v) for v in GS]
    TS = [GS[l] @ B[l]["mp"].T for l in range(NL)]
    mu = [GS[l].mean(0) for l in range(NL)]                                    # each unit's FIT mean activation
    del GS
    # PATH-1's router, for the skip arms (state entering the block -> |gelu|), fitted here on the same rows' inputs
    # is not available (the router reads the block INPUT); refit it on the last positions as PATH-1 did:
    Xin, Yin = [[] for _ in range(NL)], [[] for _ in range(NL)]
    for w in windows(fit_text, 2000, rng)[0]:
        _, _, Lw = P.full(w)
        for l in range(NL):
            Xin[l].append(ln(Lw["xin"][l], B[l]["ln1w"], B[l]["ln1b"])); Yin[l].append(np.abs(Lw["g"][l]))
    router = []
    for l in range(NL):
        X = np.concatenate([np.stack(Xin[l]), np.ones((len(Xin[l]), 1), np.float32)], 1); Y = np.stack(Yin[l])
        Bo = np.linalg.lstsq(X, Y, rcond=None)[0]; _, _, Vt = np.linalg.svd(X @ Bo, full_matrices=False)
        router.append(Bo @ Vt[:32].T @ Vt[:32])
    # closure gate: q = 192 static from the true weights reproduces each block (before any fitting)
    clo = 0.0
    for l in range(NL):
        o = Obj(l, D, False); idx = slice(0, 512)
        clo = max(clo, float(np.abs(o.fwd(XS[l][idx])[0] - TS[l][idx]).max()))
    res["gate"]["closure_maxabs"] = clo
    perm0 = [(rng.permutation(FF), rng.permutation(FF)) for _ in range(NL)]
    # fit the objects
    objs, fit_err = {}, {}
    for q in QS:
        for arm, qq in (("live", q), ("static", STATIC_Q[q]), ("traced", q)):
            objs[(arm, q)] = [Obj(l, qq, arm != "static", TRACE_ATOMS if arm == "traced" else 0) for l in range(NL)]
            fit_err[f"{arm}_{q}"] = [train(objs[(arm, q)][l], XS[l], TS[l], steps, rng) for l in range(NL)]
            print(arm, q, [round(e, 4) for e in fit_err[f"{arm}_{q}"]], flush=True)
    res["fit_rel_err"] = fit_err
    if arg("--save"):   # the fitted objects, the router and the unit means, for the A/B (ABG-1)
        sv = {}
        for (arm, q), ob in objs.items():
            for l in range(NL):
                for k, v in ob[l].p.items():
                    sv[f"{arm}_{q}.{l}.{k}"] = v
        for l in range(NL):
            sv[f"router.{l}"] = router[l].astype(np.float32); sv[f"mu.{l}"] = mu[l].astype(np.float32)
            sv[f"perm.{l}.z"] = perm0[l][0]; sv[f"perm.{l}.y"] = perm0[l][1]
        np.savez(arg("--save"), **sv)
    # score
    rows, prev_xs = [], None
    perm = perm0
    for w, _ in zip(*windows(score_text, n, rng)):
        lg, cache, Lw = P.full(w)
        r = {}
        for (arm, q), ob in objs.items():
            r[f"{arm}_{q}"] = kl(lg, last_pos(w, cache, lambda l, xh, o_: ob[l].fwd(xh[None])[0][0])[0])
        ob = objs[("live", 32)]
        r["plant_permuted_codes"] = kl(lg, last_pos(w, cache, lambda l, xh, o_: ob[l].fwd(xh[None], perm=perm[l])[0][0])[0])
        _, xs_here = last_pos(w, cache, lambda l, xh, o_: B[l]["mp"] @ gelu(B[l]["fc"] @ xh))
        if prev_xs is not None:
            r["other_window_modulation"] = kl(lg, last_pos(w, cache, lambda l, xh, o_: ob[l].fwd(xh[None], sx=o_[None])[0][0], prev_xs)[0])
        prev_xs = xs_here
        # skip arms on the true MLP, PATH-1's predicted path, zero fill and mean fill
        pr = np.stack([np.clip(np.concatenate([ln(Lw["xin"][l], B[l]["ln1w"], B[l]["ln1b"]), [1.0]]) @ router[l], 0, None) for l in range(NL)]) * P.PROJ_NORM
        r["skip"], r["skip_mean"] = {}, {}
        for f in FRACS:
            mk = top_mask(pr, f)
            for name, fill in (("skip", False), ("skip_mean", True)):
                def mlp(l, xh, o_, mk=mk, fill=fill):
                    g = gelu(B[l]["fc"] @ xh); g = g * mk[l] + (mu[l] * (1 - mk[l]) if fill else 0)
                    return B[l]["mp"] @ g
                r[name][f] = kl(lg, last_pos(w, cache, mlp)[0])
        rows.append(r)
    res.update(rows=rows, n=n, fitwin=nfw, steps=steps, qs=QS, static_q=STATIC_Q, fracs=FRACS,
               score_sha256=hashlib.sha256(score_text).hexdigest())
    json.dump(res, open(out, "w"))
    print("gate", res["gate"], "rows", len(rows))


if __name__ == "__main__":
    main()
