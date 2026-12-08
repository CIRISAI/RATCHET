#!/usr/bin/env python3
"""READ-1, read after the staked lines were scored (not staked). Two things the staked measures hide.
1. Which controls come near the reading direction: the random ones or the shuffled-label ones.
2. Key transfer scored as "the recipient gives the donor's answer", for every map and its controls. The staked measure
   ("share of the gap moved") gives about one half to any replacement that only erases the recipient's own answer.
Usage: python3 read1_posthoc.py <run dir with site*.npy and swap*.npy> <read1_result.json> <out.json>"""
import json, sys
import numpy as np
from read1 import CONTRASTS, SEED, N_CLASS, N_CTRL1, N_SWAP, N_TURN_CTRL, SITES

run, res, outp = sys.argv[1:4]
R = json.load(open(res))
names = [" ".join(c) for c in CONTRASTS]
cls = np.array([0] * N_CLASS + [1] * N_CLASS)
pairs = [(a, b) for a in SITES for b in SITES if a != b]
nv = 4 + 2 * N_TURN_CTRL
out = {"controls_at_site": {}, "swap": {}}
acc_all = []
for name in R["contrasts"]:
    ci = names.index(name)
    site = np.load(f"{run}/site{ci}.npy")
    # column layout of read1.py's plan at the site, arm C first: own (5 doses, remove, dose 1), writing (6), then 100 x (random 6, shuffled 6)
    lo = site[:, 6]
    base = lo[cls == 0].mean() - lo[cls == 1].mean()
    sh = (site[cls == 0].mean(0) - site[cls == 1].mean(0)) / base
    assert abs(sh[4] - R["contrasts"][name]["at_site"]["C"]["rank1"]["0.0"]["own"]) < 1e-5
    rand = np.array([sh[13 + 12 * k + 4] for k in range(N_CTRL1)]); shuf = np.array([sh[19 + 12 * k + 4] for k in range(N_CTRL1)])
    rrem = np.array([sh[13 + 12 * k + 5] for k in range(N_CTRL1)]); srem = np.array([sh[19 + 12 * k + 5] for k in range(N_CTRL1)])
    out["controls_at_site"][name] = {"kept_alone": {"random_median": float(np.median(rand)), "random_max": float(rand.max()),
                                                    "shuffled_median": float(np.median(shuf)), "shuffled_max": float(shuf.max())},
                                     "removed": {"random_min": float(rrem.min()), "shuffled_min": float(srem.min())}}
    sw = np.load(f"{run}/swap{ci}.npy")
    rngs = np.random.default_rng([SEED, 33, ci])
    i0, i1 = np.flatnonzero(cls == 0), np.flatnonzero(cls == 1)
    rec = np.concatenate([i0[:N_SWAP], i1[:N_SWAP]])
    don = np.concatenate([rngs.choice(i1, N_SWAP, replace=False), rngs.choice(i0, N_SWAP, replace=False)])
    assert np.abs(sw[:, len(pairs) * nv + len(SITES) - 1] - lo[don]).max() < 1e-3      # a swap after the last step gives the donor's answer
    flip = np.sign(lo[don]) != np.sign(lo[rec])
    acc = (np.sign(sw[flip]) == np.sign(lo[don][flip])[:, None]).mean(0)
    acc_all.append(acc)
    out["swap"][name] = {"swaps_whose_answers_differ": int(flip.sum())}
A = np.median(np.array(acc_all), axis=0)                 # median over contrasts
rows, wins = {}, []
for q, (a, b) in enumerate(pairs):
    v = A[q * nv:(q + 1) * nv]
    rows[f"{a}>{b}"] = {"identity": float(v[0]), "shift": float(v[1]), "turn": float(v[2]), "linear": float(v[3]),
                        "random_median": float(np.median(v[4:4 + N_TURN_CTRL])), "random_max": float(v[4:4 + N_TURN_CTRL].max()),
                        "shuffled_median": float(np.median(v[4 + N_TURN_CTRL:])), "shuffled_max": float(v[4 + N_TURN_CTRL:].max())}
    wins.append(v[2] > v[4:].max())
same = {str(s): float(A[len(pairs) * nv + j]) for j, s in enumerate(SITES)}
out["took_donor_answer"] = {"median_over_contrasts": rows, "same_site": same,
                            "share_of_pairs_where_the_turn_beats_every_control": float(np.mean(wins)),
                            "median_turn_minus_shift": float(np.median([r["turn"] - r["shift"] for r in rows.values()])),
                            "median_turn_minus_identity": float(np.median([r["turn"] - r["identity"] for r in rows.values()])),
                            "median_linear_minus_turn": float(np.median([r["linear"] - r["turn"] for r in rows.values()]))}
json.dump(out, open(outp, "w"), indent=1)
print("controls at the site, kept alone (arm C, dose 0): random median/max, shuffled median/max; removed: random min, shuffled min")
for n, c in out["controls_at_site"].items():
    k, r = c["kept_alone"], c["removed"]
    print(f"  {n:11s} {k['random_median']:.2f}/{k['random_max']:.2f}   {k['shuffled_median']:.2f}/{k['shuffled_max']:.2f}   {r['random_min']:.2f}  {r['shuffled_min']:.2f}")
t = out["took_donor_answer"]
print("took the donor's answer: turn beats every control in", round(t["share_of_pairs_where_the_turn_beats_every_control"], 3), "of pairs; turn-shift", round(t["median_turn_minus_shift"], 3),
      "turn-identity", round(t["median_turn_minus_identity"], 3), "linear-turn", round(t["median_linear_minus_turn"], 3))
print("same site:", {k: round(v, 2) for k, v in same.items()})
print("by where it is put in (b), median over a != b: identity shift turn linear | random median, max | shuffled median, max")
for b in SITES:
    rs = [rows[f"{a}>{b}"] for a in SITES if a != b]
    m = lambda k: np.median([r[k] for r in rs])
    print(f"  into {b:2d}: {m('identity'):.2f} {m('shift'):.2f} {m('turn'):.2f} {m('linear'):.2f} | {m('random_median'):.2f} {m('random_max'):.2f} | {m('shuffled_median'):.2f} {m('shuffled_max'):.2f}")
for lab, f in (("from the step before (a = b-1)", lambda a, b: a == b - 1), ("from 2-4 before", lambda a, b: 2 <= b - a <= 4), ("from 5+ before", lambda a, b: b - a >= 5),
               ("from the step after", lambda a, b: a == b + 1), ("from 2-4 after", lambda a, b: 2 <= a - b <= 4), ("from 5+ after", lambda a, b: a - b >= 5)):
    rs = [rows[f"{a}>{b}"] for a, b in pairs if f(a, b)]
    m = lambda k: np.median([r[k] for r in rs])
    print(f"  {lab:32s} n={len(rs):2d}: {m('identity'):.2f} {m('shift'):.2f} {m('turn'):.2f} {m('linear'):.2f} | {m('random_median'):.2f} {m('random_max'):.2f} | {m('shuffled_median'):.2f} {m('shuffled_max'):.2f}")
