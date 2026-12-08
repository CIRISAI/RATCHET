#!/usr/bin/env python3
"""Tables for READ1_RESULTS.md, from read1_result.json. Usage: python3 read1_report.py <read1_result.json>"""
import json, sys
import numpy as np

R = json.load(open(sys.argv[1]))
cs = R["contrasts"]
STEP = ["letters"] + [f"{'look back' if i % 2 == 0 else 'rewrite'} {i // 2 + 1}" for i in range(12)]
f2 = lambda v: "n/a" if v is None else f"{v:.2f}"

print("## Gates\n")
for k, v in R["gates"].items():
    print(f"- {k}: {v if isinstance(v, bool) else format(v, '.1e')}")
print(f"\nContrasts entered: {len(cs)} of {len(cs) + len(R.get('not_entered', {}))}. Not entered: {R.get('not_entered', {})}\n")

print("## Each contrast at its site (rank 1)\n")
print("| contrast | fit, score contrast | site | writes | arm | removed | kept only (dose 0) [95%] | controls median, max | writing dir. | test | r_sat |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for n, c in cs.items():
    if not c.get("at_site"):
        print(f"| {n} | {c['C_fit']:.2f}, {c['C_score']:.2f} | none | {c['n_w']} | | | | | | no site | |")
        continue
    for arm in "CL":
        A = c["at_site"][arm]
        h, rm = A["rank1"]["0.0"], A["rank1"]["remove"]
        tag = "thing" if A["thing"] else "shadow" if A["shadow"] else "neither"
        sat = A["r_sat"] if A["r_sat"] else "above 32"
        head = f"| {n} | {c['C_fit']:.2f}, {c['C_score']:.2f} | {c['site']} ({STEP[c['site']]}) | {c['n_w']} |" if arm == "C" else "| | | | |"
        print(f"{head} {arm} | {rm['own']:.2f} | {h['own']:.2f} [{h['own_ci'][0]:.2f}, {h['own_ci'][1]:.2f}] | {h['ctrl_median']:.2f}, {h['ctrl_max']:.2f} | {h['writing']:.2f} | {tag} | {sat} |")

print("\n## The dose curve at the site, arm C, rank 1 (own share / control median / control max)\n")
print("| contrast | 0.75 | 0.5 | 0.25 | 0.1 | 0 |")
print("|---|---|---|---|---|---|")
for n, c in cs.items():
    if c.get("at_site"):
        r1 = c["at_site"]["C"]["rank1"]
        print(f"| {n} | " + " | ".join(f"{r1[e]['own']:.2f} / {r1[e]['ctrl_median']:.2f} / {r1[e]['ctrl_max']:.2f}" for e in ("0.75", "0.5", "0.25", "0.1", "0.0")) + " |")

for arm in "CL":
    print(f"\n## Hard read by rank at the site, arm {arm} (own; best of 16 controls)\n")
    print("| contrast | 1 | 2 | 4 | 8 | 16 | 32 | rises |")
    print("|---|---|---|---|---|---|---|---|")
    for n, c in cs.items():
        if c.get("at_site"):
            A = c["at_site"][arm]
            cells = []
            for r in ("1", "2", "4", "8", "16", "32"):
                row = A["ranks"][r]["0.0"]
                best = A["rank1"]["0.0"]["ctrl_max"] if r == "1" else max(row["rand"] + row["shuf"])
                cells.append(f"{row['own']:.2f}; {best:.2f}")
            print(f"| {n} | " + " | ".join(cells) + f" | {'yes' if A['rises'] else 'no'} |")

print("\n## Lines\n")
L = R["lines"]
for k in ("P3-C", "P3-L", "P4-C", "P4-L", "P2", "T1", "T2", "T3", "K1", "K2"):
    v = dict(L[k])
    print(f"- **{k}**: holds = {v.pop('holds')}" + (f", counts against = {v.pop('counts_against')}" if "counts_against" in v else "") + f". {json.dumps(v)}")

print("\n## Key transfer: share of the gap moved, median over contrasts, by how far apart the two sites are\n")
T = L["swap_table"]["median_over_contrasts"]
print("| from a to b | pairs | identity | shift | turn | linear | best random turn | best shuffled turn |")
print("|---|---|---|---|---|---|---|---|")
groups = {}
for key, v in T.items():
    a, b = map(int, key.split(">"))
    d = b - a
    g = ("later by 1" if d == 1 else "later by 2 to 4" if 2 <= d <= 4 else "later by 5 or more" if d >= 5 else
         "earlier by 1" if d == -1 else "earlier by 2 to 4" if -4 <= d <= -2 else "earlier by 5 or more")
    groups.setdefault(g, []).append(v)
for g in ("later by 1", "later by 2 to 4", "later by 5 or more", "earlier by 1", "earlier by 2 to 4", "earlier by 5 or more"):
    rows = groups.get(g, [])
    med = lambda k: np.median([r[k] for r in rows])
    print(f"| {g} | {len(rows)} | " + " | ".join(f"{med(k):.2f}" for k in ("identity", "shift", "turn", "linear", "random_max", "shuffled_max")) + " |")
print("\nSame-site swap (the ceiling), by site: " + ", ".join(f"{s}: {v:.2f}" for s, v in L["swap_table"]["same_site"].items()))

print("\n## Moving a direction (P2)\n")
print("| contrast | site | pairs | Spearman(spread, mismatch) | median mismatch: identity, turn, linear | lowest-spread quarter |")
print("|---|---|---|---|---|---|")
for n, c in cs.items():
    if c.get("move"):
        m = c["move"]
        print(f"| {n} | {c['site']} | {len(m['rows'])} | {m['spearman_spread_mismatch_linear']:.2f} | " + ", ".join(f2(m['median_mismatch'][k]) for k in ("identity", "turn", "linear")) + f" | {m['median_mismatch_linear_lowest_spread_quarter']:.2f} |")
