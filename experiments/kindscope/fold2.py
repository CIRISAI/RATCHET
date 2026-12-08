#!/usr/bin/env python3
"""FOLD-2: the fold as found after step 12, read per scenario, and linear patches. See PREREG_FOLD2.md.

A scenario is a group of word pairs that stand in the same places in the stories (`fold_scenarios.json`, text only).
Its thing, after step 12 (site 11, the last look-back), is the span of its entered pairs' directions. For every entered
pair, at the place where its answer is written:
  own       its direction kept alone, taken away, mirrored (about the pair's own average state)
  reads     only its scenario kept; its scenario and the held ones kept; the independent, held and undeclared scenarios
            dropped, whole and with the reader's own scenario's part taken out first; spans of the same rank drawn
            through the spread of the states dropped the same two ways
  cells     each other scenario: taken away; and swapped for its coordinates at a place where one of its own words is
            the answer (one donor of each word), beside the same swap in a span drawn through the spread
  patches   the smallest linear map that makes independent scenarios unreadable to each other, at three strengths;
            the same for only the independent scenarios whose spans overlap above chance; its first-order form; random
            turns of each; their price on every byte of plain text; and the swaps again under two of them
  the turn  the pair's direction at an earlier step kept alone at step 12: copied plainly, through a rotation fitted
            on the other half of the scenarios, and through a rotation fitted there on shuffled pairs
Processor only. Run through the scheduler at low load.

Usage: python3 fold2.py <text> <TinyStories-valid.txt> fold_pairs.json fold_scenarios.json <outdir>
                        --fit LO:HI --score LO:HI [--procs 3] [--limit N] [--windows W] [--n N]"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import read1 as R1
from native import OP_REPLACE
from read1 import find_positions, run, w_collect, _init, contrast, NS, D

SITE = 11
FROM = (3, 5, 7, 9)
N = 200                 # positions per form, per split (--n changes it for an exploring run)
N_MEAN = 300            # plain windows whose every position gives the patches' centre
ENTRY, NECESSARY = 2.0, 0.5
RANK_FLOOR = 0.5        # a scenario keeps the singular directions of its pairs' unit directions at or above this
N_RAND = 10             # spans drawn through the spread, per rank and per read
N_ISO = 3               # plain random spans per rank (the gate)
N_ROT = 5               # random turns of each patch
DOSES = (0.25, 0.5, 1.0)
SLOTS = 200
SEED = 20261208
KINDS = ("held", "independent", "undeclared")


def w_states(a):
    """Replace the state after SITE, at the last position, with each given state; one logit difference per state."""
    ends, targets, xb, yb = a
    E, p, K = R1._E, R1.T - 1, targets.shape[1]
    out = np.empty((len(ends), K), np.float32)
    for i, e in enumerate(ends):
        R1._fwd(e)
        before = (E.states[SITE, p] - E.writes[SITE, p]).copy()
        for lo in range(0, K, SLOTS):
            k = min(SLOTS, K - lo)
            jobs = np.zeros((k, 7), np.float32)
            jobs[:, 0] = SITE; jobs[:, 1] = OP_REPLACE; jobs[:, 3] = 1.0; jobs[:, 4] = np.arange(k); jobs[:, 5] = SITE
            E.vecs[:k] = targets[i, lo:lo + k] - before
            out[i, lo:lo + k] = E.replay_batch(jobs, xb, yb)
    return out


def run_states(pool, ends, targets, xb, yb, chunk=10):
    tasks = [(ends[i:i + chunk], targets[i:i + chunk], xb, yb) for i in range(0, len(ends), chunk)]
    return np.concatenate(pool.map(w_states, tasks, chunksize=1))


def w_price(a):
    """Every position of a window: the next byte's loss with no patch, then under each patch applied at every position."""
    ends, path = a
    m = np.load(path)
    c, maps = m["c"].astype(np.float64), m["maps"].astype(np.float64)
    E, T = R1._E, R1.T
    out = np.empty((len(ends), len(maps) + 1, T), np.float32)
    worst = 0.0
    for i, e in enumerate(ends):
        R1._fwd(e)
        nxt = np.frombuffer(R1._TXT[e - T + 2:e + 2], np.uint8)
        base = E.logits[:T].astype(np.float64).copy()
        st = E.states[SITE, :T].astype(np.float64).copy()
        before = st - E.writes[SITE, :T]
        out[i, 0] = nll(base, nxt)
        for v, Dl in enumerate(maps):
            new = st + (st - c) @ Dl.T
            E.clear()
            E.vecs[:T] = (new - before).astype(np.float32)
            for p in range(T):
                E.op(SITE, p, OP_REPLACE, slot=p)
            E.forward()
            lg = E.logits[:T].astype(np.float64)
            if v == 0:
                worst = max(worst, float(np.abs(lg - base).max()))
            out[i, v + 1] = nll(lg, nxt)
        E.clear()
    return out, worst


def w_mean(a):
    """The sum of the state after SITE over every position of each window."""
    (ends,) = a
    tot = np.zeros(D)
    for e in ends:
        R1._fwd(e)
        tot += R1._E.states[SITE, :R1.T].astype(np.float64).sum(0)
    return tot


def windows(text, valid, region, n, rng):
    out, T = [], R1.T
    while len(out) < n:
        e = int(rng.integers(region[0] + T, region[1] - 2))
        win = text[e - T + 1:e + 2]
        if max(win) <= 127 and win[:-1] not in valid:
            out.append(e)
    return out


def nll(lg, nxt):
    z = lg - lg.max(1, keepdims=True)
    return (np.log(np.exp(z).sum(1)) - z[np.arange(len(nxt)), nxt]).astype(np.float32)


def fit_turn(Za, Zb):
    M = Zb.T @ Za
    M = M / np.abs(M).max()
    try:
        U, _, Vt = np.linalg.svd(M)
    except np.linalg.LinAlgError:
        import scipy.linalg
        U, _, Vt = scipy.linalg.svd(M, lapack_driver="gesvd")
    return U @ Vt


def orth(A, floor=1e-6):
    if A.shape[1] == 0:
        return A
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > floor * max(s[0], 1e-30)]


def haar(rng, r):
    return np.linalg.qr(rng.standard_normal((D, r)))[0]


def top_cos(A, B):
    return float(np.linalg.svd(A.T @ B, compute_uv=False)[0])


def summarise(lo, cls):
    """Per job: the contrast, the loss between the two candidate bytes, and how often the sign is right."""
    s = np.where(cls == 0, 1.0, -1.0)[:, None]
    return (lo[cls == 0].mean(0) - lo[cls == 1].mean(0)), np.logaddexp(0.0, -s * lo).mean(0), (s * lo > 0).mean(0)


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def main():
    global N
    text_path, valid_path, pairs_path, scen_path, outdir = sys.argv[1:6]
    FIT = tuple(int(v) for v in arg("--fit").split(":")); SCORE = tuple(int(v) for v in arg("--score").split(":"))
    procs, limit, W = int(arg("--procs", 3)), arg("--limit"), int(arg("--windows", 1000))
    N = int(arg("--n", N))
    os.makedirs(outdir, exist_ok=True)
    text, valid = open(text_path, "rb").read(), open(valid_path, "rb").read()
    pairs = [(p["x"], p["y"]) for p in json.load(open(pairs_path))]
    scen = json.load(open(scen_path))
    name = {f"{x}/{y}": i for i, (x, y) in enumerate(pairs)}
    todo = range(len(pairs)) if limit is None else range(int(limit))
    pool = mp.Pool(procs, initializer=_init, initargs=(text_path,))
    t0 = time.time()
    P = len(pairs)
    rows = [{"x": x, "y": y, "entered": False} for x, y in pairs]
    dirs = np.zeros((P, NS, D)); own_c = np.zeros((P, D))
    pooled, dev, spread = {}, {}, np.zeros((D, D))

    # ---- pass 1, FIT: which pairs enter, their directions and centres
    for ci in todo:
        row = rows[ci]
        try:
            ends, cls, xb, yb = find_positions(text, valid, ci, 0, FIT, N, pairs)
        except AssertionError:
            row["why"] = "too few positions"; continue
        res = run(pool, w_collect, ends, (xb, yb, False))
        lo = np.concatenate([r[0] for r in res]); st = np.concatenate([r[1] for r in res]).astype(np.float64)
        row["C_fit"] = contrast(lo, cls)
        if row["C_fit"] < ENTRY:
            row["why"] = "contrast under 2.0"; continue
        gap = st[cls == 0].mean(0) - st[cls == 1].mean(0)
        d = gap[1:] / np.linalg.norm(gap[1:], axis=1, keepdims=True)
        c = st[:, SITE].mean(0)
        v = st[:, SITE]; t = (v - c) @ d[SITE - 1]
        tg = np.stack([v - t[:, None] * d[SITE - 1], c + t[:, None] * d[SITE - 1]], 1).astype(np.float32)
        o, _, _ = summarise(run_states(pool, ends, tg, xb, yb), cls)
        row["fit_removed"], row["fit_kept"] = float(o[0] / row["C_fit"]), float(o[1] / row["C_fit"])
        if row["fit_removed"] > NECESSARY:
            row["why"] = "direction not needed after step 12"; continue
        row["entered"] = True
        dirs[ci, 1:], own_c[ci] = d, c
        pooled[ci] = st[::2][:, list(FROM) + [SITE]].astype(np.float32)
        dev[ci] = [(v[cls == k] - c).astype(np.float32) for k in (0, 1)]       # each word's places, about the pair's average
        spread += (v - c).T @ (v - c)
        print(f"fit {ci + 1}/{P} {pairs[ci]} C={row['C_fit']:.2f} removed={row['fit_removed']:.2f} {time.time() - t0:.0f}s", flush=True)
    ent = [ci for ci in todo if rows[ci]["entered"]]
    assert len(ent) >= 2, "fewer than two pairs entered"
    spread /= len(ent) * 2 * N
    ew, evec = np.linalg.eigh(spread)
    root = evec * np.sqrt(np.clip(ew, 0, None)) @ evec.T                     # spans "through the spread" are orth(root Z)
    # the patches' centre: the average state after step 12 over every position of plain FIT windows
    mends = windows(text, valid, FIT, N_MEAN, np.random.default_rng(SEED + 4))
    c = sum(pool.map(w_mean, [(mends[i:i + 10],) for i in range(0, N_MEAN, 10)], chunksize=1)) / (N_MEAN * R1.T)

    # ---- the scenarios' spans, their joints (counted from the stories), the patches
    Q, sc_names, sc_pairs = [], [], []
    for g in scen["scenarios"]:
        ks = [name[p] for p in g["pairs"] if name[p] in ent]
        if not ks:
            continue
        U, sv, _ = np.linalg.svd(dirs[ks, SITE].T, full_matrices=False)
        Q.append(U[:, sv >= RANK_FLOOR]); sc_names.append(g["scenario"]); sc_pairs.append(ks)
    m = len(Q)
    ranks = [q.shape[1] for q in Q]
    sc_of = {k: g for g, ks in enumerate(sc_pairs) for k in ks}
    J, PHI = {}, {}
    for j in scen["joints"]:
        J[(j["a"], j["b"])] = J[(j["b"], j["a"])] = j["is"]
        PHI[(j["a"], j["b"])] = PHI[(j["b"], j["a"])] = j["largest_phi"]
    kind = [[("own" if a == b else J[(sc_names[a], sc_names[b])]) for b in range(m)] for a in range(m)]
    phi = [[(1.0 if a == b else PHI[(sc_names[a], sc_names[b])]) for b in range(m)] for a in range(m)]
    rng = np.random.default_rng(SEED)
    overlap = [[top_cos(Q[a], Q[b]) if a != b else 1.0 for b in range(m)] for a in range(m)]
    chance = {}                                                            # the 99th percentile for two random spans of these ranks
    for ra in sorted(set(ranks)):
        for rb in sorted(set(ranks)):
            if ra <= rb:
                chance[(ra, rb)] = chance[(rb, ra)] = float(np.percentile([top_cos(haar(rng, ra), haar(rng, rb)) for _ in range(300)], 99))
    Qa = np.concatenate(Q, 1)
    off = np.cumsum([0] + ranks)
    G = Qa.T @ Qa
    Gt, Gs = G.copy(), G.copy()
    sparse_blocks = []
    for a in range(m):
        for b in range(m):
            if kind[a][b] == "independent":
                Gt[off[a]:off[a + 1], off[b]:off[b + 1]] = 0
                if overlap[a][b] > chance[(ranks[a], ranks[b])]:
                    Gs[off[a]:off[a + 1], off[b]:off[b + 1]] = 0
                    if a < b:
                        sparse_blocks.append([sc_names[a], sc_names[b], overlap[a][b]])
    Gi = np.linalg.inv(G)
    exact = Qa @ Gi @ (Gt - G) @ Gi @ Qa.T              # the smallest map with readings Q'(x' - c) = Gt tau
    sparse = Qa @ Gi @ (Gs - G) @ Gi @ Qa.T             # the same, for the independent blocks that overlap above chance only
    first = Qa @ (Gt - G) @ Qa.T                        # the first-order form of exact
    rots = [np.linalg.qr(rng.standard_normal((D, D)))[0] for _ in range(N_ROT)]
    maps, map_names = [np.zeros((D, D))], ["none"]
    for k, M in (("exact", exact), ("sparse", sparse)):
        for t in DOSES:
            maps.append(t * M); map_names.append(f"{k}@{t}")
    maps.append(first); map_names.append("first@1.0")
    for k, M in (("exact", exact), ("sparse", sparse), ("first", first)):
        for i, O in enumerate(rots):
            maps.append(O @ M @ O.T); map_names.append(f"{k}_turned{i}")
    Zp = np.concatenate(list(pooled.values()))[:, -1].astype(np.float64) - c
    tau = Zp @ Qa @ Gi
    gate_algebra = float(np.abs((Zp + Zp @ exact.T) @ Qa - tau @ Gt).max() / np.abs(tau @ Gt).max())
    through = lambda r: orth(root @ rng.standard_normal((D, r)))
    rand = {r: [through(r) for _ in range(N_RAND)] for r in sorted(set(ranks))}
    iso = {r: [haar(rng, r) for _ in range(N_ISO)] for r in sorted(set(ranks))}

    # ---- the turn between steps, fitted on one half of the scenarios and used on the other (no labels)
    half = rng.permutation(m) % 2
    turn = {}
    for hf in (0, 1):
        Z = np.concatenate([pooled[k] for k in ent if half[sc_of[k]] != hf]).astype(np.float64)
        Zc = Z - Z.mean(0)
        perm = rng.permutation(len(Zc))
        turn[hf] = {s: (fit_turn(Zc[:, i], Zc[:, -1]), fit_turn(Zc[:, i], Zc[perm, -1])) for i, s in enumerate(FROM)}
    del pooled

    # ---- pass 2, SCORE
    cell_keys = ("left", "loss", "swap_left", "swap_loss", "ctrl_swap_loss", "swap_loss_exact", "swap_loss_sparse")
    cells = {k: np.full((P, m), np.nan) for k in cell_keys}
    rand_left = np.full((P, max(ranks) + 1, N_RAND), np.nan); iso_left = np.full((P, max(ranks) + 1, N_ISO), np.nan)
    I = np.eye(D)
    patched = lambda x, M: x + (x - c) @ M.T
    for ci in ent:
        row, h = rows[ci], sc_of[ci]
        ends, cls, xb, yb = find_positions(text, valid, ci, 1, SCORE, N, pairs)
        res = run(pool, w_collect, ends, (xb, yb, False))
        lo = np.concatenate([r[0] for r in res]); st = np.concatenate([r[1] for r in res]).astype(np.float64)
        v, d, ca = st[:, SITE], dirs[ci, SITE], own_c[ci]
        C0, L0, A0 = summarise(lo[:, None], cls)
        row.update(C_score=float(C0[0]), loss=float(L0[0]), right=float(A0[0]), scenario=sc_names[h], half=int(half[h]))
        vc = v - ca                                     # every read of one reader is about that reader's own average state
        jobs, keys = [], []
        t = vc @ d
        for k, x in (("keep_own_direction", ca + t[:, None] * d), ("erase_own_direction", v - t[:, None] * d),
                     ("mirror_own_direction", v - 2 * t[:, None] * d)):
            jobs.append(x); keys.append(k)
        Ph = Q[h] @ Q[h].T
        sets = {k: [g for g in range(m) if kind[h][g] == k] for k in KINDS}
        keep_held = orth(np.concatenate([Q[h]] + [Q[g] for g in sets["held"]], 1))
        jobs += [ca + vc @ Ph, ca + vc @ keep_held @ keep_held.T]; keys += ["keep_scenario", "keep_scenario_and_held"]
        row["rank_scenario"], row["rank_scenario_and_held"] = int(ranks[h]), int(keep_held.shape[1])
        for k in KINDS:
            if not sets[k]:
                row["rank_drop_" + k] = 0; continue
            stack = np.concatenate([Q[g] for g in sets[k]], 1)
            whole, prot = orth(stack), orth((I - Ph) @ stack)
            row["rank_drop_" + k] = int(whole.shape[1])
            jobs += [v - vc @ whole @ whole.T, v - vc @ prot @ prot.T]; keys += [f"drop_{k}.whole", f"drop_{k}.protected"]
            for i in range(N_RAND):
                Z = root @ rng.standard_normal((D, whole.shape[1]))
                Bw, Bp = orth(Z), orth((I - Ph) @ Z)
                jobs += [v - vc @ Bw @ Bw.T, v - vc @ Bp @ Bp.T]; keys += [f"rdrop_{k}.whole.{i}", f"rdrop_{k}.protected.{i}"]
        pick = rng.integers(0, N, (2, len(v)))          # one donor of each word, per position
        for g in range(m):
            if g == h:
                continue
            Pg = Q[g] @ Q[g].T
            gone = v - vc @ Pg
            jobs.append(gone); keys.append(f"cell.{g}")
            Pr = rand[ranks[g]][0] @ rand[ranks[g]][0].T
            for w in (0, 1):
                don = dev[sc_pairs[g][0]][w][pick[w]].astype(np.float64)
                sw = gone + don @ Pg
                jobs += [sw, v - vc @ Pr + don @ Pr]; keys += [f"swap.{g}.{w}", f"cswap.{g}.{w}"]
                if kind[h][g] == "independent":
                    jobs += [patched(sw, exact), patched(sw, sparse)]; keys += [f"swap_exact.{g}.{w}", f"swap_sparse.{g}.{w}"]
        for r in rand:
            for i, B in enumerate(rand[r]):
                jobs.append(v - vc @ B @ B.T); keys.append(f"rand.{r}.{i}")
            for i, B in enumerate(iso[r]):
                jobs.append(v - vc @ B @ B.T); keys.append(f"iso.{r}.{i}")
        for k, M in zip(map_names[1:], maps[1:]):
            jobs.append(patched(v, M)); keys.append("patch." + k)
        for s in FROM:
            u0 = dirs[ci, s]
            for k, u in (("plain", u0), ("turned", turn[half[h]][s][0] @ u0), ("shuffled", turn[half[h]][s][1] @ u0)):
                u = u / np.linalg.norm(u)
                jobs.append(ca + (vc @ u)[:, None] * u); keys.append(f"turn.{s}.{k}")
                row[f"cos.{s}.{k}"] = float(u @ d)
        out = run_states(pool, ends, np.stack(jobs, 1).astype(np.float32), xb, yb)
        Cj, Lj, Aj = summarise(out, cls)
        res = {k: (float(Cj[i] / C0[0]), float(Lj[i] - L0[0]), float(Aj[i])) for i, k in enumerate(keys)}
        for k in keys:
            if k.startswith(("cell", "swap", "cswap", "rand.", "iso.", "rdrop_")):
                continue
            row[k] = {"left": res[k][0], "added_loss": res[k][1], "right": res[k][2]}
        for k in KINDS:
            for w in ("whole", "protected"):
                if sets[k]:
                    row[f"rdrop_{k}.{w}"] = {"left": [res[f"rdrop_{k}.{w}.{i}"][0] for i in range(N_RAND)],
                                             "added_loss": [res[f"rdrop_{k}.{w}.{i}"][1] for i in range(N_RAND)]}
        both = lambda key, g: (res[f"{key}.{g}.0"], res[f"{key}.{g}.1"])
        for g in range(m):
            if g == h:
                continue
            cells["left"][ci, g], cells["loss"][ci, g] = res[f"cell.{g}"][0], res[f"cell.{g}"][1]
            a, b = both("swap", g)
            cells["swap_left"][ci, g], cells["swap_loss"][ci, g] = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            a, b = both("cswap", g)
            cells["ctrl_swap_loss"][ci, g] = (a[1] + b[1]) / 2
            if kind[h][g] == "independent":                     # the swap under a patch, against that patch with no swap
                for pk in ("exact", "sparse"):
                    a, b = both("swap_" + pk, g)
                    cells["swap_loss_" + pk][ci, g] = (a[1] + b[1]) / 2 - res[f"patch.{pk}@1.0"][1]
        for r in rand:
            rand_left[ci, r] = [res[f"rand.{r}.{i}"][0] for i in range(N_RAND)]
            iso_left[ci, r] = [res[f"iso.{r}.{i}"][0] for i in range(N_ISO)]
        print(f"score {pairs[ci]} C={C0[0]:.2f} jobs={len(keys)} {time.time() - t0:.0f}s", flush=True)

    # ---- the price on every byte of plain text
    wends = windows(text, valid, SCORE, W, np.random.default_rng(SEED + 1))
    mp_path = os.path.join(outdir, "maps.npz")
    np.savez(mp_path, c=c, maps=np.array(maps, np.float32))
    res = pool.map(w_price, [(wends[i:i + 10], mp_path) for i in range(0, W, 10)], chunksize=1)
    pool.close()
    nl = np.concatenate([r[0] for r in res])                 # windows x (1 + maps) x T
    gate_none = max(r[1] for r in res)
    per_win = nl.mean(2)
    br = np.random.default_rng(SEED + 2)
    price = {"base_loss": float(per_win[:, 0].mean())}
    for i, k in enumerate(map_names):
        dlt = per_win[:, i + 1] - per_win[:, 0]
        boot = [dlt[br.integers(0, W, W)].mean() for _ in range(1000)]
        price[k] = {"added_loss": float(dlt.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}

    sv = lambda M: [float(x) for x in np.linalg.svd(M, compute_uv=False)[:8]]
    ev = np.linalg.eigvalsh(G)
    json.dump({"site": SITE, "fit": FIT, "score": SCORE, "n_per_form": N, "centre_windows": N_MEAN, "pairs": rows, "entered": len(ent),
               "scenarios": [{"scenario": sc_names[g], "pairs": [f"{pairs[k][0]}/{pairs[k][1]}" for k in sc_pairs[g]], "rank": ranks[g],
                              "half": int(half[g])} for g in range(m)],
               "kind": kind, "phi": phi, "overlap": overlap,
               "chance_p99": {f"{a},{b}": v for (a, b), v in chance.items()},
               "gram": {"smallest": float(ev[0]), "largest": float(ev[-1]), "total_rank": int(sum(ranks))},
               "patch": {"exact_singular": sv(exact), "sparse_singular": sv(sparse), "first_singular": sv(first), "sparse_blocks": sparse_blocks},
               "gates": {"none_patch_max_logit_change": gate_none, "algebra_relative_error": gate_algebra},
               "price": price, "windows": W, "seconds": time.time() - t0},
              open(os.path.join(outdir, "fold2_raw.json"), "w"), indent=0)
    np.savez_compressed(os.path.join(outdir, "fold2_arrays.npz"), entered=np.array(ent), rand_left=rand_left, iso_left=iso_left,
                        dirs=dirs[:, SITE].astype(np.float32), own_c=own_c.astype(np.float32), c=c.astype(np.float32),
                        Q=Qa.astype(np.float32), ranks=np.array(ranks), **cells)
    print("done", round(time.time() - t0), "s; entered", len(ent), "of", len(list(todo)), "; scenarios", m)


if __name__ == "__main__":
    main()
