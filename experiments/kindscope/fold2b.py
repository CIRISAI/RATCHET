#!/usr/bin/env python3
"""FOLD-2b: the swap of FOLD-2 with what it varies put right. See PREREG_FOLD2B.md.

FOLD-2 swapped another scenario's coordinates for those at a place where that scenario's own word is the answer, so it
varied whether the scenario was being answered as well as its value. Here the value of scenario G at a place where pair
A is answered is read from the window the model is shown: the last of G's words in the 128 bytes before A's word
(none, if there is none). For every entered pair A, at its answer places, and every other scenario G:
  text      the association, over A's places in the text, of G's window value with A's answer (no model)
  carried   whether G's window value can be read from the state after step 12 at A's places: from the whole state,
            from G's answer span Q_G, from a span M fitted at A's places from the window label alone, from a span of
            Q_G's rank drawn through the spread, and with the labels shuffled
  swaps     the receiving state's coordinates in a span replaced by a donor's. Donors are states at A's own answer
            places with the same answer word: K whose window holds another value of G, K + K (two disjoint sets) whose
            window holds the same value, K whose window holds no word of G. Spans: Q_G, M, and the drawn span.
            Beside them FOLD-2's swap (a donor at G's own answer place). A's FIT places are split in two: M and the
            reading directions are fitted on one half and every donor comes from the other.
Value harm = added loss with other-value donors minus with same-value donors. Its noise = one same-value set minus the
other. Processor only. Run through the scheduler at low load.

Usage: python3 fold2b.py <text> <TinyStories-valid.txt> fold_pairs.json fold_scenarios.json <outdir>
                         --fit LO:HI --score LO:HI [--procs 3] [--limit N] [--n N]"""
import json, os, re, sys, time
import multiprocessing as mp
import numpy as np
import read1 as R1
from native import OP_REPLACE
from read1 import find_positions, run, w_collect, _init, contrast, first_diff, NS, D
from fold2 import run_states, orth, top_cos, summarise, arg, SITE, ENTRY, NECESSARY, RANK_FLOOR, SLOTS

N = 400                 # positions per form, per split
K = 3                   # donors averaged per receiving state, per kind of donor
MIN_LEVEL = 10          # places a value of G needs, in the half of A's FIT places the spans are fitted on, to count as a level
M_RANK = 3              # the most directions the span fitted from the window label keeps
MIN_RECV = 40           # receiving states a cell needs to be scored
TEXT_CAP = 20000        # places per word counted for the text table
SEED = 20261209
T = R1.T


def w_ragged(a):
    """Replace the state after SITE at the last position with each given state; a different number per position."""
    ends, targets, xb, yb = a
    E, p = R1._E, T - 1
    out = []
    for e, tg in zip(ends, targets):
        R1._fwd(e)
        before = (E.states[SITE, p] - E.writes[SITE, p]).copy()
        o = np.empty(len(tg), np.float32)
        for lo in range(0, len(tg), SLOTS):
            k = min(SLOTS, len(tg) - lo)
            jobs = np.zeros((k, 7), np.float32)
            jobs[:, 0] = SITE; jobs[:, 1] = OP_REPLACE; jobs[:, 3] = 1.0; jobs[:, 4] = np.arange(k); jobs[:, 5] = SITE
            E.vecs[:k] = tg[lo:lo + k] - before
            o[lo:lo + k] = E.replay_batch(jobs, xb, yb)
        out.append(o)
    return out


def last_values(text, ends, k, word_re, word_at, m):
    """Per place and scenario: the level of the last of the scenario's words in the window before the answer's word; -1 if none."""
    out = np.full((len(ends), m), -1, np.int16)
    for i, e in enumerate(ends):
        for mt in word_re.finditer(text, int(e) - T + 1, int(e) - k + 1):
            g, lv = word_at[mt.group(1)]
            out[i, g] = lv
    return out


def text_table(text, region, X, Y, word_re, word_at, m, nlev):
    """Counts over the places of X and of Y in a region: [answer, scenario, level or none]."""
    k = first_diff(X, Y)
    tab = np.zeros((2, m, nlev + 1), np.int64)
    for c, w in ((0, X), (1, Y)):
        pat = re.compile(rb" " + w.encode() + rb"(?![A-Za-z'])")
        cand = np.array([mt.start() + k for mt in pat.finditer(text, region[0], region[1])], dtype=np.int64)
        cand = cand[cand - (T - 1) >= region[0]]
        if len(cand) > TEXT_CAP:
            cand = cand[np.linspace(0, len(cand) - 1, TEXT_CAP).astype(int)]
        val = last_values(text, cand, k, word_re, word_at, m)
        for g in range(m):
            tab[c, g] += np.bincount(np.where(val[:, g] < 0, nlev, val[:, g]), minlength=nlev + 1)
    return tab


def cramer(t2):
    """A 2 x L table of counts (levels with 20 or more): n, raw V, corrected V, degrees of freedom, log-odds of answer 0 per level."""
    keep = t2.sum(0) >= 20
    t = t2[:, keep].astype(np.float64)
    n = t.sum()
    lo = np.full(t2.shape[1], np.nan)
    lo[keep] = np.log((t[0] + 0.5) / (t[1] + 0.5))
    if t.shape[1] < 2 or n < 1 or t.sum(1).min() == 0:
        return int(n), None, None, 0, lo
    ex = np.outer(t.sum(1), t.sum(0)) / n
    chi = ((t - ex) ** 2 / ex).sum()
    df = t.shape[1] - 1
    return int(n), float(np.sqrt(chi / n)), float(np.sqrt(max(0.0, chi / n - df / (n - 1)))), df, lo


def label(n, raw, cor, df):
    if raw is None or n < 300:
        return "undeclared"
    if cor >= 0.15 and raw * np.sqrt(n) >= 5:
        return "held"
    if raw + 2 * np.sqrt(df / n) < 0.15:
        return "independent"
    return "undeclared"


def auc(s, y):
    """Area under the curve for scores s, y true for the first level."""
    a, b = s[y], s[~y]
    if len(a) == 0 or len(b) == 0:
        return None
    r = np.argsort(np.argsort(np.concatenate([a, b]))) + 1.0
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def main():
    global N
    text_path, valid_path, pairs_path, scen_path, outdir = sys.argv[1:6]
    FIT = tuple(int(v) for v in arg("--fit").split(":")); SCORE = tuple(int(v) for v in arg("--score").split(":"))
    procs, limit = int(arg("--procs", 3)), arg("--limit")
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
    dirs = np.zeros((P, D)); own_c = np.zeros((P, D))
    fit, spread = {}, np.zeros((D, D))

    # ---- pass 1, FIT: which pairs enter (FOLD-2's rule), their directions, centres and states
    for ci in todo:
        row = rows[ci]
        try:
            ends, cls, xb, yb = find_positions(text, valid, ci, 0, FIT, N, pairs)
        except AssertionError:
            row["why"] = "too few positions"; continue
        res = run(pool, w_collect, ends, (xb, yb, False))
        lo = np.concatenate([r[0] for r in res]); v = np.concatenate([r[1] for r in res])[:, SITE].astype(np.float64)
        row["C_fit"] = contrast(lo, cls)
        if row["C_fit"] < ENTRY:
            row["why"] = "contrast under 2.0"; continue
        gap = v[cls == 0].mean(0) - v[cls == 1].mean(0)
        d = gap / np.linalg.norm(gap)
        c = v.mean(0)
        t = (v - c) @ d
        tg = (v - t[:, None] * d)[:, None].astype(np.float32)
        o, _, _ = summarise(run_states(pool, ends, tg, xb, yb), cls)
        row["fit_removed"] = float(o[0] / row["C_fit"])
        if row["fit_removed"] > NECESSARY:
            row["why"] = "direction not needed after step 12"; continue
        row["entered"] = True
        dirs[ci], own_c[ci] = d, c
        fit[ci] = (ends, cls, v.astype(np.float32))
        spread += (v - c).T @ (v - c)
        print(f"fit {ci + 1}/{P} {pairs[ci]} C={row['C_fit']:.2f} removed={row['fit_removed']:.2f} {time.time() - t0:.0f}s", flush=True)
    ent = [ci for ci in todo if rows[ci]["entered"]]
    assert len(ent) >= 2, "fewer than two pairs entered"
    spread /= len(ent) * 2 * N
    ew, evec = np.linalg.eigh(spread)
    root = evec * np.sqrt(np.clip(ew, 0, None)) @ evec.T

    # ---- the scenarios: spans as FOLD-2, words as the text gives them
    Q, sc_names, sc_pairs, sc_words = [], [], [], []
    for g in scen["scenarios"]:
        ks = [name[p] for p in g["pairs"] if name[p] in ent]
        if not ks:
            continue
        U, sv, _ = np.linalg.svd(dirs[ks].T, full_matrices=False)
        Q.append(U[:, sv >= RANK_FLOOR]); sc_names.append(g["scenario"]); sc_pairs.append(ks); sc_words.append(sorted(g["words"]))
    m = len(Q)
    ranks = [q.shape[1] for q in Q]
    sc_of = {k: g for g, ks in enumerate(sc_pairs) for k in ks}
    nlev = max(len(w) for w in sc_words)
    word_at = {w.encode(): (g, i) for g, ws in enumerate(sc_words) for i, w in enumerate(ws)}
    word_re = re.compile(rb" (" + b"|".join(sorted(word_at, key=len, reverse=True)) + rb")(?![A-Za-z'])")
    J, PHI = {}, {}
    for j in scen["joints"]:
        J[(j["a"], j["b"])] = J[(j["b"], j["a"])] = j["is"]
        PHI[(j["a"], j["b"])] = PHI[(j["b"], j["a"])] = j["largest_phi"]
    rng = np.random.default_rng(SEED)
    Rs = [orth(root @ rng.standard_normal((D, r))) for r in ranks]            # one span of Q_G's rank drawn through the spread
    overlap = [[top_cos(Q[a], Q[b]) if a != b else 1.0 for b in range(m)] for a in range(m)]

    # ---- the text alone: G's window value against A's answer, on each half
    tabs = {}
    for ci in ent:
        tabs[ci] = [text_table(text, reg, pairs[ci][0], pairs[ci][1], word_re, word_at, m, nlev) for reg in (FIT, SCORE)]
    print(f"text tables {time.time() - t0:.0f}s", flush=True)

    # ---- pass 2, SCORE
    cells = []
    worst_same = 0.0
    for ci in ent:
        row, h = rows[ci], sc_of[ci]
        X, Y = pairs[ci]
        kd = first_diff(X, Y)
        prng = np.random.default_rng([SEED, ci])
        ends, cls, xb, yb = find_positions(text, valid, ci, 1, SCORE, N, pairs)
        res = run(pool, w_collect, ends, (xb, yb, False))
        lo = np.concatenate([r[0] for r in res]).astype(np.float64); v = np.concatenate([r[1] for r in res])[:, SITE].astype(np.float64)
        endsF, clsF, vF = fit[ci]; vF = vF.astype(np.float64)
        valS = last_values(text, ends, kd, word_re, word_at, m)
        valF = last_values(text, endsF, kd, word_re, word_at, m)
        ca, sgn = own_c[ci], np.where(cls == 0, 1.0, -1.0)
        row.update(C_score=contrast(lo, cls), loss=float(np.logaddexp(0, -sgn * lo).mean()), scenario=sc_names[h])
        fa = np.arange(len(endsF)) % 2 == 0                                    # FIT places split in two: spans and directions from one
        fb = ~fa                                                               # half, donors from the other, so no donor helped fit a span
        cmean = np.stack([vF[fa & (clsF == k)].mean(0) for k in (0, 1)])
        zF, zS = vF - cmean[clsF], v - cmean[cls]                              # about the answer's own average: the label is the window's
        jobs = [[v[i].astype(np.float32)] for i in range(len(ends))]           # job 0: the state itself (the gate)
        book = [[] for _ in range(len(ends))]                                  # per job: (cell, span, kind, donor's level)
        made = {}
        for g in range(m):
            if g == h:
                continue
            n_t, raw, cor, df, lodds = cramer(tabs[ci][0][:, g, :nlev])
            n_s, raw_s, cor_s, df_s, _ = cramer(tabs[ci][1][:, g, :nlev])
            cell = {"pair": f"{X}/{Y}", "scenario": sc_names[g], "story_joint": J[(sc_names[h], sc_names[g])],
                    "story_phi": PHI[(sc_names[h], sc_names[g])], "overlap": overlap[h][g], "rank": ranks[g],
                    "text_n": n_t, "text_v_raw": raw, "text_v": cor, "text_df": df, "text_joint": label(n_t, raw, cor, df),
                    "text_n_score": n_s, "text_v_score": cor_s, "text_joint_score": label(n_s, raw_s, cor_s, df_s),
                    "none_share": float((valS[:, g] < 0).mean()), "scored": False}
            cells.append(cell)
            cnt = np.bincount(valF[fa, g][valF[fa, g] >= 0], minlength=nlev)
            lev = [int(l) for l in np.argsort(-cnt) if cnt[l] >= MIN_LEVEL]
            cell["levels"] = [sc_words[g][l] for l in lev]
            if len(lev) < 2:
                cell["why"] = "fewer than two values of the scenario at these places"; continue
            # the span fitted at these places from the window label alone
            mu = np.stack([zF[fa & (valF[:, g] == l)].mean(0) for l in lev])
            w8 = np.sqrt(cnt[lev])[:, None]
            B = (mu - (mu * w8 ** 2).sum(0) / (w8 ** 2).sum()) * w8
            _, sv, Vt = np.linalg.svd(B, full_matrices=False)
            Mg = Vt[:min(len(lev) - 1, M_RANK)].T
            cell.update(m_rank=Mg.shape[1], m_cos_q=top_cos(Mg, Q[g]), m_cos_own=float(np.abs(Mg.T @ dirs[ci]).max()),
                        m_cos_own_span=top_cos(Mg, Q[h]))
            # can the value be read at these places? the two commonest levels, direction from FIT, read on SCORE
            a, b = lev[0], lev[1]
            wd = mu[0] - mu[1]
            sel = (valS[:, g] == a) | (valS[:, g] == b)
            ya = valS[sel, g] == a
            cell["read_n"] = [int(ya.sum()), int((~ya).sum())]
            if min(cell["read_n"]) >= 5:
                zs = zS[sel]
                selF = fa & ((valF[:, g] == a) | (valF[:, g] == b))
                lab = prng.permutation(valF[selF, g])
                ws = zF[selF][lab == a].mean(0) - zF[selF][lab == b].mean(0)
                proj = lambda S: zs @ (S @ (S.T @ wd))
                cell["auc"] = {"whole": auc(zs @ wd, ya), "q": auc(proj(Q[g]), ya), "m": auc(proj(Mg), ya),
                               "drawn": auc(proj(Rs[g]), ya), "shuffled": auc(zs @ ws, ya), "own_direction": auc(zs @ dirs[ci], ya)}
            # the swaps
            pools = {(k, l): np.flatnonzero(fb & (clsF == k) & (valF[:, g] == l)) for k in (0, 1) for l in lev}
            none = {k: np.flatnonzero(fb & (clsF == k) & (valF[:, g] < 0)) for k in (0, 1)}
            pk = sc_pairs[g][0]
            _, pcls, pv = fit[pk]
            pdev = pv.astype(np.float64) - own_c[pk]
            spans = (("q", Q[g]), ("m", Mg), ("drawn", Rs[g]))
            recv = []
            for i in np.flatnonzero(valS[:, g] >= 0):
                l, k = int(valS[i, g]), int(cls[i])
                if l not in lev:
                    continue
                same = pools[(k, l)]
                oth = np.concatenate([pools[(k, l2)] for l2 in lev if l2 != l])
                if len(same) < 2 * K or len(oth) < K:
                    continue
                recv.append(i)
                sm = prng.choice(same, 2 * K, replace=False)
                ot = prng.choice(oth, K, replace=False)
                donors = [("other", j) for j in ot] + [("same1", j) for j in sm[:K]] + [("same2", j) for j in sm[K:]]
                for sn, S in spans:
                    for kind, j in donors:
                        if sn == "drawn" and kind == "same2":
                            continue
                        jobs[i].append((v[i] + S @ (S.T @ (vF[j] - v[i]))).astype(np.float32))
                        book[i].append((len(cells) - 1, sn, kind, int(valF[j, g])))
                if len(none[k]) >= K:
                    for j in prng.choice(none[k], K, replace=False):
                        jobs[i].append((v[i] + Q[g] @ (Q[g].T @ (vF[j] - v[i]))).astype(np.float32))
                        book[i].append((len(cells) - 1, "q", "none", -1))
                y = pdev[prng.choice(np.flatnonzero(pcls == prng.integers(2)))]
                jobs[i].append((v[i] - Q[g] @ (Q[g].T @ (v[i] - ca)) + Q[g] @ (Q[g].T @ y)).astype(np.float32))
                book[i].append((len(cells) - 1, "q", "presence", -1))
            made[len(cells) - 1] = (np.array(recv, int), lodds, g)
        idx = [i for i in range(len(ends)) if len(jobs[i]) > 1]
        tasks = ((ends[idx[a:a + 8]], [np.stack(jobs[i]) for i in idx[a:a + 8]], xb, yb) for a in range(0, len(idx), 8))
        outs = [o for part in pool.imap(w_ragged, tasks, chunksize=1) for o in part]
        del jobs
        acc = {}
        for i, o in zip(idx, outs):
            worst_same = max(worst_same, abs(float(o[0]) - lo[i]))
            s = sgn[i]
            for (cid, sn, kind, dl), val in zip(book[i], o[1:]):
                acc.setdefault((cid, i), {}).setdefault((sn, kind), []).append((float(val), dl))
        base_loss = np.logaddexp(0, -sgn * lo)
        for cid, (recv, lodds, g) in made.items():
            cell = cells[cid]
            cell["n_recv"] = int(len(recv))
            if len(recv) < MIN_RECV:
                cell["why"] = f"fewer than {MIN_RECV} receiving states"; continue
            L = {}                                                           # per (span, kind): added loss per receiving state, mean over donors
            slope = {sn: [0.0, 0.0, 0.0, 0] for sn in ("q", "m", "drawn")}  # sum dm*dt, sum dt*dt, sum dm*sign(dt), count
            for i in recv:
                a = acc[(cid, i)]
                s = sgn[i]
                for key, vals in a.items():
                    L.setdefault(key, []).append(np.logaddexp(0, -s * np.array([x for x, _ in vals])).mean() - base_loss[i])
                l = int(valS[i, g])
                for sn in slope:
                    ref = np.mean([x for x, _ in a[(sn, "same1")]])
                    for x, dl in a[(sn, "other")]:
                        dt = s * (lodds[dl] - lodds[l])
                        if not np.isfinite(dt):
                            continue
                        dm = s * (x - ref)
                        slope[sn][0] += dm * dt; slope[sn][1] += dt * dt; slope[sn][2] += dm * np.sign(dt); slope[sn][3] += 1
            L = {k: np.array(x) for k, x in L.items()}
            cell["scored"] = True
            cell["base_loss"] = float(base_loss[recv].mean())
            for sn in ("q", "m", "drawn"):
                vh = L[(sn, "other")] - L[(sn, "same1")]
                o = {"other": float(L[(sn, "other")].mean()), "same1": float(L[(sn, "same1")].mean()),
                     "value_harm": float(vh.mean()), "value_harm_se": float(vh.std(ddof=1) / np.sqrt(len(vh))),
                     "text_slope": (slope[sn][0] / slope[sn][1]) if slope[sn][1] > 0 else None,
                     "signed_move": (slope[sn][2] / slope[sn][3]) if slope[sn][3] else None, "text_moves": slope[sn][3]}
                if sn != "drawn":
                    o["same2"] = float(L[(sn, "same2")].mean())
                    o["noise"] = float((L[(sn, "same1")] - L[(sn, "same2")]).mean())
                cell[sn] = o
            cell["presence_harm"] = float(L[("q", "presence")].mean())
            if ("q", "none") in L and len(L[("q", "none")]) == len(recv):
                cell["absence_harm"] = float((L[("q", "none")] - L[("q", "same1")]).mean())
        print(f"score {pairs[ci]} cells {sum(1 for c in made if cells[c]['scored'])}/{m - 1} jobs {sum(len(o) for o in outs)} {time.time() - t0:.0f}s", flush=True)
        json.dump({"n": N, "k": K, "site": SITE, "pairs": rows, "scenarios": [{"name": sc_names[g], "rank": ranks[g], "pairs": [f"{pairs[k][0]}/{pairs[k][1]}" for k in sc_pairs[g]],
                                                                             "words": sc_words[g]} for g in range(m)],
                   "cells": cells, "gate_same_state": worst_same, "fit": list(FIT), "score": list(SCORE)},
                  open(os.path.join(outdir, "fold2b_raw.json"), "w"))
    print(f"done {time.time() - t0:.0f} s; entered {len(ent)} of {P}; scenarios {m}; cells {len(cells)}, scored {sum(c['scored'] for c in cells)}")


if __name__ == "__main__":
    main()
