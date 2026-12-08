#!/usr/bin/env python3
"""READ-1: the read about a span, with a dose and matched controls, and the turn between two steps.
Frozen design: PREREG_READ1.md. Processor only (the engine in wasm/, built natively).

Usage: python3 read1.py <slice16M.txt> <TinyStories-valid.txt> <outdir> [--procs 8] [--smoke]

--smoke runs the whole path on one word pair that is in no stake, with small counts, and prints gates, shapes and
timings only. It writes its numbers to <outdir>/smoke.json."""
import json, hashlib, os, pickle, re, sys, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "wasm"))
from native import (Engine, D, NS, MODEL, OP_REPLACE, OP_READ_SPAN_ABOUT, OP_REMOVE_SPAN_ABOUT)

SEED = 20261207
T = 128                                    # bytes the model is shown, ending just before the answer byte
FIT, SCORE = (0, 8_000_000), (8_000_000, 16_000_000)
CONTRASTS = [("was", "were"), ("is", "are"), ("has", "have"), ("he", "she"), ("his", "her"), ("it", "they"),
             ("is", "was"), ("can", "could"), ("will", "would"), ("this", "that"), ("and", "but"), ("in", "on"),
             ("happy", "sad"), ("big", "little"), ("said", "asked"), ("girl", "boy")]
N_CLASS = 300                              # positions per form, per split
SITES = list(range(1, NS))                 # the state after site 0 is the same for every position of a contrast
DOSES = [0.75, 0.5, 0.25, 0.1, 0.0]
RANKS = [1, 2, 4, 8, 16, 32]
N_CTRL1 = 100                              # control draws of each kind at rank 1, at the contrast's site
N_CTRLR = 8                                # control draws of each kind at ranks above 1, and in the map
MAP_RANKS = [1, 4, 16]
MAP_N = 100                                # positions per form in the map over all sites
ENTRY = 2.0                                # a contrast is scored if its fit-split contrast is at least this
NECESSARY = 0.5
CARRY = 0.2
SATURATED = 0.8
N_SWAP = 100                               # recipients per form in the key transfer
N_TURN_CTRL = 10                           # random turns, and turns fitted on shuffled pairs, per pair of sites
RIDGE = 1e-3
SLOTS = 200


def first_diff(x, y):
    k = 0
    while x[k] == y[k]:
        k += 1
    return k


def find_positions(text, valid, ci, split, region, n, contrasts):
    """n positions per form: the offset of the last byte shown (the answer byte is the next one)."""
    X, Y = contrasts[ci]
    k = first_diff(X, Y)
    ends, cls = [], []
    for c, w in ((0, X), (1, Y)):
        pat = re.compile(rb" " + w.encode() + rb"(?![A-Za-z'])")
        cand = np.array([m.start() + k for m in pat.finditer(text, region[0], region[1])], dtype=np.int64)
        cand = cand[cand - (T - 1) >= region[0]]
        rng = np.random.default_rng([SEED, ci, c, split])
        got = 0
        for e in rng.permutation(cand):
            win = text[e - T + 1:e + 1]
            if max(win) > 127 or win in valid:
                continue
            ends.append(int(e)); cls.append(c); got += 1
            if got == n:
                break
        assert got == n, (contrasts[ci], w, got)
    return np.array(ends), np.array(cls), ord(X[k]), ord(Y[k])


# ---------------------------------------------------------------- workers
_E = None
_TXT = None
_CACHE = {}


def _init(text_path):
    global _E, _TXT
    _E = Engine()
    _TXT = open(text_path, "rb").read()


def _fwd(e):
    _E.clear()
    _E.forward(_TXT[e - T + 1:e + 1])


def w_collect(a):
    ends, xb, yb, grads = a
    p = T - 1
    lo = np.empty(len(ends), np.float32)
    st = np.empty((len(ends), NS, D), np.float32)
    wr = np.empty((len(ends), NS, D), np.float32)
    gr = np.empty((len(ends), NS, D), np.float32) if grads else None
    for i, e in enumerate(ends):
        _fwd(e)
        lo[i] = _E.logits[p, xb] - _E.logits[p, yb]
        st[i] = _E.states[:, p]
        wr[i] = _E.writes[:, p]
        if grads:
            _E.backward([(p, xb, 1.0), (p, yb, -1.0)])
            gr[i] = _E.gwrites[:, p]
    return lo, st, wr, gr


def _plan(path):
    if path not in _CACHE:
        _CACHE.clear()
        _CACHE[path] = pickle.load(open(path, "rb"))
    return _CACHE[path]


def w_plan(a):
    """A plan is a list of loads; a load is (vectors to place from slot 0, jobs). One row of answers per position."""
    ends, xb, yb, path = a
    loads = _plan(path)
    out = np.empty((len(ends), sum(len(j) for _, j in loads)), np.float32)
    for i, e in enumerate(ends):
        _fwd(e)
        o = 0
        for vecs, jobs in loads:
            _E.vecs[:len(vecs)] = vecs
            out[i, o:o + len(jobs)] = _E.replay_batch(jobs, xb, yb)
            o += len(jobs)
    return out


def w_transfer(a):
    """Replace the recipient's state after site b, at the last position, with the donor's state after site a, moved
    by each map. Columns: for each ordered pair (a, b): identity, shift, turn, linear, the random turns, the shuffled
    turns; then the same-site swap for each site."""
    ends, donors, xb, yb, path = a
    m = _plan(path)
    mats = np.load(m["mats"], mmap_mode="r")           # pair, matrix, D, D
    mu, pairs = m["mu"], m["pairs"]                    # mu: NS x D (pooled fit means)
    nv = 2 + mats.shape[1]
    p = T - 1
    out = np.empty((len(ends), len(pairs) * nv + len(SITES)), np.float32)
    for i, e in enumerate(ends):
        _fwd(e)
        before = (_E.states[:, p] - _E.writes[:, p]).copy()
        dst = donors[i].astype(np.float32)
        vecs = np.empty((len(pairs) * nv + len(SITES), D), np.float32)
        jobs = np.zeros((len(vecs), 7), np.float32)
        for q, (sa, sb) in enumerate(pairs):
            x = dst[sa]
            dx = x - mu[sa]
            z = np.empty((nv, D), np.float32)
            z[0] = x
            z[1] = dx + mu[sb]
            z[2:] = np.asarray(mats[q]) @ dx + mu[sb]
            vecs[q * nv:(q + 1) * nv] = z - before[sb]
            jobs[q * nv:(q + 1) * nv, 0] = sb
        for j, s in enumerate(SITES):
            vecs[len(pairs) * nv + j] = dst[s] - before[s]
            jobs[len(pairs) * nv + j, 0] = s
        jobs[:, 1] = OP_REPLACE
        jobs[:, 3] = 1.0
        jobs[:, 5] = jobs[:, 0]
        for o in range(0, len(vecs), SLOTS):
            n = min(SLOTS, len(vecs) - o)
            _E.vecs[:n] = vecs[o:o + n]
            jj = jobs[o:o + n].copy()
            jj[:, 4] = np.arange(n)
            out[i, o:o + n] = _E.replay_batch(jj, xb, yb)
    return out


# ---------------------------------------------------------------- fits (float64, main process)
def unit(v):
    return v / np.linalg.norm(v)


def krylov(Xc, y, r):
    """Orthonormal basis of span{b, Ab, ..., A^(r-1) b}, A = Xc' Xc, b = Xc' y: the directions of partial least
    squares, in order. Row 0 is the unit difference of the two class means when the classes are balanced."""
    A = Xc.T @ Xc
    V = np.zeros((r, Xc.shape[1]))
    v = Xc.T @ y
    for j in range(r):
        for _ in range(2):
            v = v - V[:j].T @ (V[:j] @ v)
        n = np.linalg.norm(v)
        assert n > 1e-9 * np.sqrt(np.trace(A)), "the Krylov sequence stopped early"
        V[j] = v / n
        v = A @ V[j]
    return V


def random_span(rng, r):
    q, _ = np.linalg.qr(rng.standard_normal((D, r)))
    return q.T


def balanced_shuffle(rng, y):
    return y[rng.permutation(len(y))]


def procrustes(Za, Zb):
    """R (orthogonal) and s with Zb ~ s Za R'. Rows are examples, already centred."""
    U, _, Vt = np.linalg.svd(Zb.T @ Za)
    return U @ Vt, np.linalg.norm(Zb) / np.linalg.norm(Za)


def haar(rng):
    q, r = np.linalg.qr(rng.standard_normal((D, D)))
    return q * np.sign(np.diag(r))


def contrast(lo, cls):
    return float(lo[cls == 0].mean() - lo[cls == 1].mean())


def shares(out, cls, base):
    """Share of the contrast that survives, per job (column)."""
    return (out[cls == 0].mean(0) - out[cls == 1].mean(0)) / base


class Plan:
    """Packs spans into loads of at most SLOTS vectors, and remembers what each job is."""
    def __init__(self):
        self.loads, self.keys = [], []
        self._v, self._j = [], []

    def _flush(self):
        if self._j:
            self.loads.append((np.array(self._v, np.float32), np.array(self._j, np.float32)))
            self._v, self._j = [], []

    def span(self, site, basis, centre, arms, key):
        """arms: doses (a number) and/or "remove". key is a tuple; the arm is appended to it."""
        r = len(basis)
        if len(self._v) + r + 1 > SLOTS:
            self._flush()
        slot = len(self._v)
        self._v.extend(basis.astype(np.float32)); self._v.append(centre.astype(np.float32))
        for a in arms:
            kind, dose = (OP_REMOVE_SPAN_ABOUT, 0.0) if a == "remove" else (OP_READ_SPAN_ABOUT, a)
            self._j.append([site, kind, r, dose, slot, site, 0])
            self.keys.append(key + (a,))

    def write_mean(self, site, mean_write, key):
        if len(self._v) + 1 > SLOTS:
            self._flush()
        slot = len(self._v)
        self._v.append(mean_write.astype(np.float32))
        self._j.append([site, OP_REPLACE, 0, 1.0, slot, site, 0])
        self.keys.append(key)

    def save(self, path):
        self._flush()
        pickle.dump(self.loads, open(path, "wb"), protocol=4)
        return path


def run(pool, fn, ends, extra, chunk=10):
    tasks = [(ends[i:i + chunk],) + extra for i in range(0, len(ends), chunk)]
    return pool.map(fn, tasks, chunksize=1)


def pct(a, q):
    return float(np.percentile(a, q))


def boot_ci(out_col, cls, base_lo, rng, n=1000):
    ix0, ix1 = np.flatnonzero(cls == 0), np.flatnonzero(cls == 1)
    v = np.empty(n)
    for b in range(n):
        a0, a1 = rng.choice(ix0, len(ix0)), rng.choice(ix1, len(ix1))
        v[b] = (out_col[a0].mean() - out_col[a1].mean()) / (base_lo[a0].mean() - base_lo[a1].mean())
    return [pct(v, 2.5), pct(v, 97.5)]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    text_path, valid_path, outdir = sys.argv[1:4]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 8
    smoke = "--smoke" in sys.argv
    os.makedirs(os.path.join(outdir, "plans"), exist_ok=True)
    t0 = time.time()
    text, valid = open(text_path, "rb").read(), open(valid_path, "rb").read()
    contrasts = [("day", "night")] if smoke else CONTRASTS
    n_class, n_ctrl1, n_ctrlr, map_n, n_swap, n_tc = (40, 6, 2, 10, 10, 2) if smoke else (N_CLASS, N_CTRL1, N_CTRLR, MAP_N, N_SWAP, N_TURN_CTRL)
    arms = DOSES + ["remove"]
    pool = mp.Pool(procs, initializer=_init, initargs=(text_path,))
    R = {"status": "smoke" if smoke else "run", "seed": SEED, "T": T, "digests": {
        "text": sha(text_path), "valid": sha(valid_path), "model": sha(MODEL),
        "engine": sha(os.path.join(HERE, "wasm", "src", "lib.rs")), "script": sha(os.path.abspath(__file__))},
        "contrasts": {}, "gates": {}}
    timing = {}

    # ---- 1. fit split: states, writes, gradients
    F, S = {}, {}
    for ci, (X, Y) in enumerate(contrasts):
        ends, cls, xb, yb = find_positions(text, valid, ci, 0, FIT, n_class, contrasts)
        res = run(pool, w_collect, ends, (xb, yb, True))
        F[ci] = dict(ends=ends, cls=cls, xb=xb, yb=yb, lo=np.concatenate([r[0] for r in res]),
                     st=np.concatenate([r[1] for r in res]).astype(np.float64),
                     wr=np.concatenate([r[2] for r in res]).astype(np.float64),
                     gr=np.concatenate([r[3] for r in res]).astype(np.float64))
    timing["fit collect"] = time.time() - t0

    # ---- 2. spans
    rng = np.random.default_rng([SEED, 99])
    rmax = max(RANKS)
    for ci in F:
        f = F[ci]
        y = np.where(f["cls"] == 0, 1.0, -1.0)
        f["C"] = contrast(f["lo"], f["cls"])
        f["entered"] = bool(f["C"] >= ENTRY) or smoke
        f["mu"] = f["st"].mean(0)                                      # NS x D
        f["wmean"] = f["wr"].mean(0)
        f["own"], f["wri"], f["shuf1"], f["rand1"], f["shufR"], f["randR"] = {}, {}, {}, {}, {}, {}
        for s in SITES:
            Xc = f["st"][:, s] - f["mu"][s]
            f["own"][s] = krylov(Xc, y, rmax)
            f["wri"][s] = np.linalg.svd(f["gr"][:, s], full_matrices=False)[2][:rmax]
            f["shuf1"][s] = np.array([unit(Xc.T @ balanced_shuffle(rng, y)) for _ in range(n_ctrl1)])
            f["rand1"][s] = np.array([unit(rng.standard_normal(D)) for _ in range(n_ctrl1)])
            f["shufR"][s] = [krylov(Xc, balanced_shuffle(rng, y), rmax) for _ in range(n_ctrlr)]
            f["randR"][s] = [random_span(rng, rmax) for _ in range(n_ctrlr)]

    # ---- 3. the contrast's site, and the writes that carry it (fit split)
    zero = np.zeros(D)
    for ci in F:
        f = F[ci]
        P = Plan()
        for s in SITES:
            P.span(s, f["own"][s][:1], f["mu"][s], ["remove"], ("rem", s))
            P.write_mean(s, f["wmean"][s], ("wm", s))
        path = P.save(os.path.join(outdir, "plans", f"fit{ci}.pkl"))
        out = np.concatenate(run(pool, w_plan, f["ends"], (f["xb"], f["yb"], path)))
        sh = dict(zip(P.keys, shares(out, f["cls"], f["C"])))
        f["rem_fit"] = {s: float(sh[("rem", s, "remove")]) for s in SITES}
        f["wloss"] = {s: float(1 - sh[("wm", s)]) for s in SITES}
        hit = [s for s in SITES if f["rem_fit"][s] <= NECESSARY]
        f["site"] = hit[0] if hit else None
        f["n_w"] = int(sum(v >= CARRY for v in f["wloss"].values()))
    timing["fit site"] = time.time() - t0

    # ---- 4a. score split: states
    for ci, (X, Y) in enumerate(contrasts):
        ends, cls, xb, yb = find_positions(text, valid, ci, 1, SCORE, n_class, contrasts)
        res = run(pool, w_collect, ends, (xb, yb, False))
        S[ci] = dict(ends=ends, cls=cls, lo=np.concatenate([r[0] for r in res]), st=np.concatenate([r[1] for r in res]))
        S[ci]["C"] = contrast(S[ci]["lo"], cls)
    timing["score collect"] = time.time() - t0

    # ---- maps between sites, from the pooled fit states of the scored contrasts (no labels)
    scored = [ci for ci in F if F[ci]["entered"]]
    Z = np.concatenate([F[ci]["st"] for ci in scored])                # n x NS x D
    mu = Z.mean(0)
    Zc = Z - mu
    pairs = [(a, b) for a in SITES for b in SITES if a != b]
    mats = np.lib.format.open_memmap(os.path.join(outdir, "mats.npy"), mode="w+", dtype=np.float32, shape=(len(pairs), 2 + 2 * n_tc, D, D))
    lin = {}
    rngm = np.random.default_rng([SEED, 77])
    for q, (a, b) in enumerate(pairs):
        Rt, sc = procrustes(Zc[:, a], Zc[:, b])
        G = Zc[:, a].T @ Zc[:, a]
        A = (Zc[:, b].T @ Zc[:, a]) @ np.linalg.inv(G + RIDGE * np.trace(G) / D * np.eye(D))
        lin[(a, b)] = (Rt, A)
        mats[q, 0], mats[q, 1] = sc * Rt, A
        for k in range(n_tc):
            mats[q, 2 + k] = sc * haar(rngm)
            mats[q, 2 + n_tc + k] = sc * procrustes(Zc[:, a], Zc[rngm.permutation(len(Zc)), b])[0]
    mats.flush()
    del mats
    mpath = os.path.join(outdir, "plans", "maps.pkl")
    pickle.dump({"mats": os.path.join(outdir, "mats.npy"), "mu": mu.astype(np.float32), "pairs": pairs}, open(mpath, "wb"))
    nv = 4 + 2 * n_tc
    timing["maps"] = time.time() - t0

    rngb = np.random.default_rng([SEED, 55])
    gate_e1, gate_replay = 0.0, 0.0
    for ci in scored:
        f, sc = F[ci], S[ci]
        name = " ".join(contrasts[ci])
        C = {"x": chr(f["xb"]), "y": chr(f["yb"]), "C_fit": f["C"], "C_score": sc["C"], "site": f["site"], "n_w": f["n_w"],
             "removal_fit_by_site": f["rem_fit"], "write_loss_fit_by_site": f["wloss"]}
        R["contrasts"][name] = C
        st = f["site"]

        # ---- 4b. at the contrast's site: rank 1 with many controls, the ranks above with a few; both arms
        if st is not None:
            P = Plan()
            for arm, centre in (("C", f["mu"][st]), ("L", zero)):
                P.span(st, f["own"][st][:1], centre, arms + [1.0], (arm, 1, "own", 0))
                P.span(st, f["wri"][st][:1], centre, arms, (arm, 1, "writing", 0))
                for k in range(n_ctrl1):
                    P.span(st, f["rand1"][st][k:k + 1], centre, arms, (arm, 1, "rand", k))
                    P.span(st, f["shuf1"][st][k:k + 1], centre, arms, (arm, 1, "shuf", k))
                for r in RANKS[1:]:
                    P.span(st, f["own"][st][:r], centre, arms, (arm, r, "own", 0))
                    P.span(st, f["wri"][st][:r], centre, arms, (arm, r, "writing", 0))
                    for k in range(n_ctrlr):
                        P.span(st, f["randR"][st][k][:r], centre, arms, (arm, r, "rand", k))
                        P.span(st, f["shufR"][st][k][:r], centre, arms, (arm, r, "shuf", k))
            path = P.save(os.path.join(outdir, "plans", f"site{ci}.pkl"))
            out = np.concatenate(run(pool, w_plan, sc["ends"], (f["xb"], f["yb"], path)))
            np.save(os.path.join(outdir, f"site{ci}.npy"), out)
            sh = shares(out, sc["cls"], sc["C"])
            ix = {k: i for i, k in enumerate(P.keys)}
            for arm in "CL":
                gate_e1 = max(gate_e1, float(np.abs(out[:, ix[(arm, 1, "own", 0, 1.0)]] - sc["lo"]).max()))
            C["at_site"] = {}
            for arm in "CL":
                A = {"rank1": {}, "ranks": {}}
                for a in arms:
                    ctl = np.array([sh[ix[(arm, 1, kind, k, a)]] for kind in ("rand", "shuf") for k in range(n_ctrl1)])
                    own = float(sh[ix[(arm, 1, "own", 0, a)]])
                    A["rank1"][str(a)] = {
                        "own": own, "own_ci": boot_ci(out[:, ix[(arm, 1, "own", 0, a)]], sc["cls"], sc["lo"], rngb),
                        "writing": float(sh[ix[(arm, 1, "writing", 0, a)]]),
                        "ctrl_min": float(ctl.min()), "ctrl_p05": pct(ctl, 5), "ctrl_median": pct(ctl, 50),
                        "ctrl_p95": pct(ctl, 95), "ctrl_max": float(ctl.max()),
                        "rand_median": pct(ctl[:n_ctrl1], 50), "shuf_median": pct(ctl[n_ctrl1:], 50)}
                r1 = A["rank1"]
                above = [r1[str(e)]["own"] > r1[str(e)]["ctrl_max"] for e in DOSES]
                inside = [r1[str(e)]["own"] <= r1[str(e)]["ctrl_p95"] for e in DOSES]
                widens = (r1["0.0"]["own"] - r1["0.0"]["ctrl_median"]) > (r1["0.75"]["own"] - r1["0.75"]["ctrl_median"])
                breaks = r1["remove"]["own"] <= NECESSARY and r1["remove"]["own"] < r1["remove"]["ctrl_p05"]
                A["above_every_control_by_dose"] = above
                A["widens"] = bool(widens)
                A["removal_breaks"] = bool(breaks)
                A["thing"] = bool(all(above) and widens)
                A["shadow"] = bool(inside[-1] and sum(inside) >= 3 and breaks)
                A["sufficient_by_bar"] = bool(r1["0.0"]["own"] >= 0.5 and r1["0.0"]["own"] > r1["0.0"]["ctrl_max"])
                for r in RANKS:
                    row = {}
                    for a in arms:
                        row[str(a)] = {"own": float(sh[ix[(arm, r, "own", 0, a)]]), "writing": float(sh[ix[(arm, r, "writing", 0, a)]])}
                        if r > 1:
                            row[str(a)]["rand"] = [float(sh[ix[(arm, r, "rand", k, a)]]) for k in range(n_ctrlr)]
                            row[str(a)]["shuf"] = [float(sh[ix[(arm, r, "shuf", k, a)]]) for k in range(n_ctrlr)]
                    A["ranks"][str(r)] = row
                hard = [A["ranks"][str(r)]["0.0"]["own"] for r in RANKS]
                sat = [r for r, v in zip(RANKS, hard) if v >= SATURATED]
                A["r_sat"] = sat[0] if sat else None
                A["rises"] = bool(all(hard[i + 1] >= hard[i] - 0.05 for i in range(len(hard) - 1)))
                C["at_site"][arm] = A

        # ---- 4c. the map over all sites (descriptive), on the first map_n positions of each form
        sel = np.concatenate([np.flatnonzero(sc["cls"] == c)[:map_n] for c in (0, 1)])
        P = Plan()
        for s in SITES:
            for arm, centre in (("C", f["mu"][s]), ("L", zero)):
                for r in MAP_RANKS:
                    P.span(s, f["own"][s][:r], centre, arms, (s, arm, r, "own", 0))
                    P.span(s, f["wri"][s][:r], centre, arms, (s, arm, r, "writing", 0))
                    for k in range(n_ctrlr):
                        P.span(s, f["randR"][s][k][:r], centre, arms, (s, arm, r, "rand", k))
                        P.span(s, f["shufR"][s][k][:r], centre, arms, (s, arm, r, "shuf", k))
        path = P.save(os.path.join(outdir, "plans", f"map{ci}.pkl"))
        out = np.concatenate(run(pool, w_plan, sc["ends"][sel], (f["xb"], f["yb"], path)))
        np.save(os.path.join(outdir, f"map{ci}.npy"), out)
        base = contrast(sc["lo"][sel], sc["cls"][sel])
        sh = shares(out, sc["cls"][sel], base)
        ix = {k: i for i, k in enumerate(P.keys)}
        C["map"] = {"C_subset": base, "cells": {}}
        for s in SITES:
            for arm in "CL":
                for r in MAP_RANKS:
                    for a in arms:
                        ctl = [float(sh[ix[(s, arm, r, kind, k, a)]]) for kind in ("rand", "shuf") for k in range(n_ctrlr)]
                        C["map"]["cells"][f"{s}|{arm}|{r}|{a}"] = [round(float(sh[ix[(s, arm, r, "own", 0, a)]]), 4),
                                                                   round(float(sh[ix[(s, arm, r, "writing", 0, a)]]), 4),
                                                                   round(min(ctl), 4), round(max(ctl), 4)]

        # ---- 4d. key transfer: the donor is a position of the other form
        rngs = np.random.default_rng([SEED, 33, ci])
        i0, i1 = np.flatnonzero(sc["cls"] == 0), np.flatnonzero(sc["cls"] == 1)
        rec = np.concatenate([i0[:n_swap], i1[:n_swap]])
        don = np.concatenate([rngs.choice(i1, n_swap, replace=False), rngs.choice(i0, n_swap, replace=False)])
        tasks = [(sc["ends"][rec[i:i + 5]], sc["st"][don[i:i + 5]], f["xb"], f["yb"], mpath) for i in range(0, len(rec), 5)]
        out = np.concatenate(pool.map(w_transfer, tasks, chunksize=1))
        np.save(os.path.join(outdir, f"swap{ci}.npy"), out)
        o = np.where(sc["cls"][don] == 0, 1.0, -1.0)                    # Amendment 1: +1 when the donor is the X form
        gap = (o * (sc["lo"][don] - sc["lo"][rec])).sum()
        moved = (o[:, None] * (out - sc["lo"][rec][:, None])).sum(0) / gap
        flip = np.sign(sc["lo"][don]) != np.sign(sc["lo"][rec])
        acc = (np.sign(out[flip]) == np.sign(sc["lo"][don][flip])[:, None]).mean(0)
        C["swap"] = {"pairs_whose_answers_differ": int(flip.sum()),
                     "moved": {f"{a}>{b}": [round(float(v), 4) for v in moved[q * nv:(q + 1) * nv]] for q, (a, b) in enumerate(pairs)},
                     "took_donor_answer": {f"{a}>{b}": [round(float(v), 4) for v in acc[q * nv:q * nv + 4]] for q, (a, b) in enumerate(pairs)},
                     "same_site_moved": {str(s): round(float(moved[len(pairs) * nv + j]), 4) for j, s in enumerate(SITES)},
                     "same_site_took_donor_answer": {str(s): round(float(acc[len(pairs) * nv + j]), 4) for j, s in enumerate(SITES)}}

        # ---- 4e. direction transport (P2): remove d_a at a; remove the moved direction at b
        if st is not None and st <= NS - 4:
            P = Plan()
            tp = [(a, b) for a in range(st, NS) for b in range(a + 1, NS)]
            for a in range(st, NS):
                P.span(a, f["own"][a][:1], f["mu"][a], ["remove"], ("own", a, a))
            spread = {}
            for a, b in tp:
                d = f["own"][a][0]
                Rt, A = lin[(a, b)]
                for nm, v in (("identity", d), ("turn", Rt @ d), ("linear", A @ d)):
                    P.span(b, unit(v)[None], f["mu"][b], ["remove"], (nm, a, b))
                sv = np.linalg.svd(A @ f["own"][a][:8].T, compute_uv=False)
                spread[(a, b)] = float(np.log(sv[0] / sv[-1]))
            path = P.save(os.path.join(outdir, "plans", f"move{ci}.pkl"))
            out = np.concatenate(run(pool, w_plan, sc["ends"], (f["xb"], f["yb"], path)))
            sh = dict(zip([k[:3] for k in P.keys], shares(out, sc["cls"], sc["C"])))
            rows = [{"a": a, "b": b, "spread": spread[(a, b)], "removed_at_a": float(sh[("own", a, a)]),
                     "removed_at_b_own": float(sh[("own", b, b)]),
                     **{nm: float(sh[(nm, a, b)]) for nm in ("identity", "turn", "linear")}} for a, b in tp]
            from scipy.stats import spearmanr
            mis = [abs(r["linear"] - r["removed_at_a"]) for r in rows]
            sp = [r["spread"] for r in rows]
            order = np.argsort(sp)
            C["move"] = {"rows": rows, "spearman_spread_mismatch_linear": float(spearmanr(sp, mis)[0]),
                         "median_mismatch": {nm: float(np.median([abs(r[nm] - r["removed_at_a"]) for r in rows])) for nm in ("identity", "turn", "linear")},
                         "median_mismatch_linear_lowest_spread_quarter": float(np.median(np.array(mis)[order[:max(1, len(order) // 4)]]))}
        gate_replay = max(gate_replay, float(np.abs(np.concatenate(run(pool, w_plan, sc["ends"][:20], (f["xb"], f["yb"], _noop_plan(outdir))))[:, 0] - sc["lo"][:20]).max()))
        timing[name] = time.time() - t0
        json.dump(R, open(os.path.join(outdir, "partial.json"), "w"))
    pool.close()

    R["not_entered"] = {" ".join(contrasts[ci]): F[ci]["C"] for ci in F if not F[ci]["entered"]}
    R["gates"] = {"dose 1 leaves the answer as it was (worst, logits)": gate_e1, "a replay with nothing set gives the answer (worst, logits)": gate_replay}
    R["gates"]["pass"] = bool(gate_e1 <= 1e-3 and gate_replay <= 1e-3)
    R["lines"] = lines(R, pairs, nv, n_tc)
    R["timing_seconds"] = timing
    if smoke:
        json.dump(R, open(os.path.join(outdir, "smoke.json"), "w"), indent=1)
        print("smoke: gates", R["gates"], "| contrasts", len(R["contrasts"]), "| seconds", round(time.time() - t0, 1))
        print("finite:", all(np.isfinite(v) for c in R["contrasts"].values() for v in c["map"]["cells"].values() for v in v))
        print("timing", {k: round(v, 1) for k, v in timing.items()})
    else:
        json.dump(R, open(os.path.join(outdir, "read1_result.json"), "w"), indent=1)
        print("done", round(time.time() - t0, 1), "s; gates", R["gates"])


def _noop_plan(outdir):
    path = os.path.join(outdir, "plans", "noop.pkl")
    if not os.path.exists(path):
        P = Plan()
        P.span(1, np.eye(D)[:1], np.zeros(D), [1.0], ("noop",))
        P.save(path)
    return path


def lines(R, pairs, nv, n_tc):
    """The staked lines, each scored by the rule in PREREG_READ1.md."""
    L = {}
    cs = R["contrasts"]
    with_site = {n: c for n, c in cs.items() if c.get("at_site")}
    for arm in "CL":
        things = [n for n, c in with_site.items() if c["at_site"][arm]["thing"]]
        shadows = [n for n, c in with_site.items() if c["at_site"][arm]["shadow"]]
        L[f"P3-{arm}"] = {"things": things, "shadows": shadows, "holds": bool(things and shadows), "counts_against": not things}
        multi = [n for n, c in with_site.items() if c["n_w"] >= 2]
        sat = {n: c["at_site"][arm]["r_sat"] for n, c in with_site.items()}
        L[f"P4-{arm}"] = {"r_sat": sat, "carried_at_more_than_one_write": multi,
                          "holds": bool(multi and all(sat[n] != 1 for n in multi)),
                          "counts_against": bool(with_site and all(v == 1 for v in sat.values()))}
    mv = {n: c["move"]["spearman_spread_mismatch_linear"] for n, c in cs.items() if c.get("move")}
    if mv:
        v = np.array(list(mv.values()))
        L["P2"] = {"spearman_by_contrast": mv, "median": float(np.median(v)), "share_positive": float((v > 0).mean()),
                   "holds": bool(np.median(v) >= 0.3 and (v > 0).mean() >= 0.75)}
    else:
        L["P2"] = {"holds": None, "note": "no contrast had a site early enough"}
    med = lambda key: np.median(np.array([c["swap"]["moved"][key] for c in cs.values()]), axis=0)
    t1, d_shift, d_lin, rows = [], [], [], {}
    for a, b in pairs:
        m = med(f"{a}>{b}")
        ident, shift, turn, linear, ctl = m[0], m[1], m[2], m[3], m[4:]
        t1.append(turn > ctl.max()); d_shift.append(turn - shift); d_lin.append(linear - turn)
        rows[f"{a}>{b}"] = {"identity": float(ident), "shift": float(shift), "turn": float(turn), "linear": float(linear),
                            "random_max": float(ctl[:n_tc].max()), "shuffled_max": float(ctl[n_tc:].max())}
    same = {s: float(np.median([c["swap"]["same_site_moved"][s] for c in cs.values()])) for s in map(str, SITES)}
    L["T1"] = {"share_of_pairs_where_the_turn_beats_every_control": float(np.mean(t1)), "holds": bool(np.mean(t1) >= 0.9)}
    L["T2"] = {"median_turn_minus_shift": float(np.median(d_shift)), "holds": bool(np.median(d_shift) >= 0.05)}
    L["T3"] = {"median_linear_minus_turn": float(np.median(d_lin)), "holds": bool(np.median(d_lin) <= 0.05)}
    suff = [n for n, c in with_site.items() if c["at_site"]["C"]["sufficient_by_bar"]]
    L["K1"] = {"sufficient_by_bar": suff, "of": len(with_site), "holds": bool(with_site and len(suff) >= 0.75 * len(with_site))}
    wins = [n for n, c in with_site.items() if c["at_site"]["C"]["rank1"]["0.0"]["writing"] > c["at_site"]["C"]["rank1"]["0.0"]["own"]]
    L["K2"] = {"writing_keeps_more": wins, "of": len(with_site), "holds": bool(with_site and len(wins) > 0.5 * len(with_site))}
    L["swap_table"] = {"median_over_contrasts": rows, "same_site": same}
    return L


if __name__ == "__main__":
    main()
