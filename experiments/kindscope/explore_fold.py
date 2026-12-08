#!/usr/bin/env python3
"""Exploration, not a stake: the fold. Many word choices on one carrier, and how they sit together.

For every pair of words that stand in the same places in the stories (mined from the text alone), at the place where
the answer is written: the pair's reading direction after each step, then
  overlap     the angle between two pairs' directions at one step,
  cross-talk  how much of pair B's contrast is left when pair A's direction is taken away at B's step, and how much is
              carried when only A's direction is kept (about B's average state),
  the turn    whether a later step holds a turned copy of the same directions: cos(R d_a, d_b) under the rotation
              fitted between the two steps' states, beside the plain cos(d_a, d_b).
Text: the 16 MB slice READ-1 used (already read). Processor only; run it through the scheduler at low load.

Usage: python3 explore_fold.py <slice16M.txt> <TinyStories-valid.txt> <pairs.json> <outdir> [--procs 3] [--limit N]"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import read1 as R1
from native import OP_REPLACE
from read1 import Plan, find_positions, run, w_collect, w_plan, _init, contrast, shares, SITES, D, NS

N = 400            # positions per form: the first half fits the direction, the second half is read
N_X = 100          # positions per form of pair B used for cross-talk
ENTRY, NECESSARY = 2.0, 0.5


VARIANTS = ["keep_orth", "keep_metric", "erase_orth", "erase_metric", "mirror_orth", "mirror_metric", "shift_by_gap"]
N_G = 50           # positions per form whose gradient is taken (the reader's side of the pairing)


def w_states(a):
    """Replace the state after one site, at the last position, with each given state; one answer per given state."""
    ends, targets, site, xb, yb = a
    E, p, K = R1._E, R1.T - 1, targets.shape[1]
    out = np.empty((len(ends), K), np.float32)
    jobs = np.zeros((K, 7), np.float32)
    jobs[:, 0] = site; jobs[:, 1] = OP_REPLACE; jobs[:, 3] = 1.0; jobs[:, 4] = np.arange(K); jobs[:, 5] = site
    for i, e in enumerate(ends):
        R1._fwd(e)
        before = (E.states[site, p] - E.writes[site, p]).copy()
        E.vecs[:K] = targets[i] - before
        out[i] = E.replay_batch(jobs, xb, yb)
    return out


def run_states(pool, ends, targets, site, xb, yb, chunk=10):
    tasks = [(ends[i:i + chunk], targets[i:i + chunk], site, xb, yb) for i in range(0, len(ends), chunk)]
    return np.concatenate(pool.map(w_states, tasks, chunksize=1))


def fit_turn(Za, Zb):
    """The rotation of read1.procrustes; falls back to the slower LAPACK routine when the fast one does not converge."""
    M = Zb.T @ Za
    assert np.isfinite(M).all(), "non-finite states"
    M = M / np.abs(M).max()
    try:
        U, _, Vt = np.linalg.svd(M)
    except np.linalg.LinAlgError:
        import scipy.linalg
        U, _, Vt = scipy.linalg.svd(M, lapack_driver="gesvd")
    return U @ Vt


def main():
    text_path, valid_path, pairs_path, outdir = sys.argv[1:5]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 3
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    os.makedirs(os.path.join(outdir, "plans"), exist_ok=True)
    text, valid = open(text_path, "rb").read(), open(valid_path, "rb").read()
    pairs = [(p["x"], p["y"]) for p in json.load(open(pairs_path))][:limit]
    pool = mp.Pool(procs, initializer=_init, initargs=(text_path,))
    t0 = time.time()
    P = len(pairs)
    Dm, MU = np.zeros((P, NS, D)), np.zeros((P, NS, D))
    GAP, G, SPREAD = np.zeros((P, NS, D)), np.zeros((P, NS, D)), {}
    info, keep, pooled = [], {}, []
    fit = np.r_[0:N // 2, N:N + N // 2]
    test = np.r_[N // 2:N, N + N // 2:2 * N]
    for ci, (X, Y) in enumerate(pairs):
        try:
            ends, cls, xb, yb = find_positions(text, valid, ci, 2, (0, 16_000_000), N, pairs)
        except AssertionError:
            info.append({"x": X, "y": Y, "entered": False, "why": "too few positions"}); continue
        res = run(pool, w_collect, ends, (xb, yb, False))
        lo = np.concatenate([r[0] for r in res]); st = np.concatenate([r[1] for r in res]).astype(np.float64)
        C_fit, C_test = contrast(lo[fit], cls[fit]), contrast(lo[test], cls[test])
        row = {"x": X, "y": Y, "C_fit": C_fit, "C_test": C_test, "entered": bool(C_fit >= ENTRY)}
        info.append(row)
        if not row["entered"]:
            continue
        MU[ci] = st[fit].mean(0)
        dm = st[fit][cls[fit] == 0].mean(0) - st[fit][cls[fit] == 1].mean(0)
        GAP[ci] = dm
        row["gap_norm"] = [float(np.linalg.norm(dm[s])) for s in range(NS)]
        Dm[ci, 1:] = dm[1:] / np.linalg.norm(dm[1:], axis=1, keepdims=True)
        pl = Plan()
        for s in SITES:
            pl.span(s, Dm[ci, s][None], MU[ci, s], ["remove", 0.0], (s,))
        path = pl.save(os.path.join(outdir, "plans", f"own{ci}.pkl"))
        out = np.concatenate(run(pool, w_plan, ends[test], (xb, yb, path)))
        sh = dict(zip(pl.keys, shares(out, cls[test], C_test)))
        row["removed_by_site"] = [float(sh[(s, "remove")]) for s in SITES]
        row["kept_by_site"] = [float(sh[(s, 0.0)]) for s in SITES]
        tx = np.r_[N // 2:N // 2 + N_X, N + N // 2:N + N // 2 + N_X]
        hit = [s for s in SITES if sh[(s, "remove")] <= NECESSARY]
        row["site"] = hit[0] if hit else None
        keep[ci] = dict(ends=ends[tx], cls=cls[tx], lo=lo[tx], xb=xb, yb=yb)
        pooled.append(st[fit][::4].astype(np.float32))
        # the reader's side: the gradient of the answer's contrast at every step, averaged over this pair's positions
        gx = np.r_[N // 2 + N_X:N // 2 + N_X + N_G, N + N // 2 + N_X:N + N // 2 + N_X + N_G]
        G[ci] = np.concatenate([r[3] for r in run(pool, w_collect, ends[gx], (xb, yb, True))]).astype(np.float64).mean(0)
        s = row["site"]
        if s is not None:
            # states built by hand at the pair's own step: the read about the average in the plain inner product and
            # in the inner product of this pair's own spread; the erasure; the mirror (the other answer with no donor)
            c, d = MU[ci, s], Dm[ci, s]
            S = np.cov((st[fit][:, s] - c).T)
            SPREAD[ci] = S.astype(np.float32)
            u = S @ d / (d @ S @ d)
            v = st[tx][:, s]
            t = (v - c) @ d
            sign = np.where(cls[tx] == 0, -1.0, 1.0)[:, None]
            tg = np.stack([c + t[:, None] * d, c + t[:, None] * u, v - t[:, None] * d, v - t[:, None] * u,
                           v - 2 * t[:, None] * d, v - 2 * t[:, None] * u, v + sign * dm[s]], 1).astype(np.float32)
            o = run_states(pool, ends[tx], tg, s, xb, yb)
            sv = shares(o, cls[tx], contrast(lo[tx], cls[tx]))
            row["variants"] = {k: float(x) for k, x in zip(VARIANTS, sv)}
            row["length_kept_over_whole"] = float(np.linalg.norm(tg[:, 0], axis=1).mean() / np.linalg.norm(v, axis=1).mean())
            row["cos_gradient_gap"] = float(G[ci, s] @ d / np.linalg.norm(G[ci, s]))
            row["cos_gradient_spread_gap"] = float(G[ci, s] @ u / (np.linalg.norm(G[ci, s]) * np.linalg.norm(u)))
        if ci % 10 == 0:
            print(f"pass 1: {ci + 1}/{P} {X}/{Y} C={C_fit:.2f} site={row.get('site')} {time.time() - t0:.0f}s", flush=True)
    ent = [ci for ci in range(P) if info[ci].get("entered")]
    np.savez_compressed(os.path.join(outdir, "directions.npz"), D=Dm.astype(np.float32), MU=MU.astype(np.float32), entered=np.array(ent),
                        GAP=GAP.astype(np.float32), G=G.astype(np.float32),
                        spread_of=np.array(sorted(SPREAD)), spread=np.array([SPREAD[k] for k in sorted(SPREAD)]))
    # the pairing: reader A's gradient on pair B's gap, at every step, scaled so that A on A is 1
    with np.errstate(divide="ignore", invalid="ignore"):
        M = np.einsum("asd,bsd->sab", G[ent], GAP[ent]) / np.einsum("asd,asd->sa", G[ent], GAP[ent])[:, :, None]
    np.save(os.path.join(outdir, "pairing.npy"), M.astype(np.float32))
    json.dump(info, open(os.path.join(outdir, "pairs_info.json"), "w"), indent=0)

    # ---- cross-talk at B's own step
    Xrem, Xkeep = np.full((P, P), np.nan), np.full((P, P), np.nan)
    for b in ent:
        s = info[b].get("site")
        if s is None:
            continue
        k = keep[b]
        pl = Plan()
        for a in ent:
            pl.span(s, Dm[a, s][None], MU[b, s], ["remove", 0.0], (a,))
        path = pl.save(os.path.join(outdir, "plans", f"x{b}.pkl"))
        out = np.concatenate(run(pool, w_plan, k["ends"], (k["xb"], k["yb"], path)))
        sh = dict(zip(pl.keys, shares(out, k["cls"], contrast(k["lo"], k["cls"]))))
        for a in ent:
            Xrem[b, a], Xkeep[b, a] = sh[(a, "remove")], sh[(a, 0.0)]
        if b % 10 == 0:
            print(f"pass 2: pair {b} {time.time() - t0:.0f}s", flush=True)
    pool.close()
    np.savez_compressed(os.path.join(outdir, "crosstalk.npz"), removed=Xrem, kept=Xkeep)

    # ---- the turn between steps, on the pooled states (no labels)
    np.save(os.path.join(outdir, "pooled_states.npy"), np.concatenate(pooled))
    Z = np.concatenate(pooled).astype(np.float64)
    Zc = Z - Z.mean(0)
    rng = np.random.default_rng(R1.SEED + 5)
    turn = {}
    for a in SITES:
        for b in SITES:
            if a >= b:
                continue
            Rt = fit_turn(Zc[:, a], Zc[:, b])
            Rs = fit_turn(Zc[:, a], Zc[rng.permutation(len(Zc)), b])
            plain = np.array([Dm[c, a] @ Dm[c, b] for c in ent])
            moved = np.array([(Rt @ Dm[c, a]) @ Dm[c, b] for c in ent])
            shuf = np.array([(Rs @ Dm[c, a]) @ Dm[c, b] for c in ent])
            turn[f"{a}>{b}"] = {"plain": float(np.median(plain)), "turned": float(np.median(moved)), "shuffled_turn": float(np.median(shuf)),
                                "turned_better_in": float((moved > plain).mean())}
    json.dump({"turn": turn, "entered": len(ent), "pairs": P, "pooled_states": len(Z), "seconds": time.time() - t0},
              open(os.path.join(outdir, "fold_summary.json"), "w"), indent=1)
    print("done", round(time.time() - t0), "s; entered", len(ent), "of", P)


if __name__ == "__main__":
    main()
