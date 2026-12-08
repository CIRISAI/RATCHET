#!/usr/bin/env python3
"""Scenarios: the kinds of place in a story where one of several words comes next. Text only; no model is run.

A scenario is a connected group of the mined pairs (`fold_pairs.json`): words joined, directly or through others, by
standing after the same word and before the same word or mark. Its choices are its pairs.

Two scenarios are then declared, from the stories alone, as one of
  held         the stories decide them together: some pair of one and some pair of the other go together across stories
  independent  the stories decide them apart: no pair of one goes with any pair of the other
  undeclared   too few stories hold both, or the association is between the two bars
For a pair of pairs (x/y, u/v) that share no word: over the stories that hold x or y, and u or v, with neither count
tied, phi is the correlation of [more x than y] with [more u than v], counted when 300 stories or more qualify, and
z = |phi| * sqrt(stories). Two scenarios are HELD when some pair of pairs has |phi| >= 0.15 and z >= 5. They are
INDEPENDENT when every pair of pairs is counted and each has |phi| + 2 / sqrt(stories) < 0.15 (the count could not
hide an association of the held size). Anything else is undeclared. Every joint carries the largest |phi| counted.

Usage: python3 fold_scenarios.py <slice16M.txt> fold_pairs.json fold_scenarios.json"""
import collections, json, math, re, sys
import numpy as np

HELD, Z_HELD, N_MIN = 0.15, 5.0, 300


def groups_of(pairs):
    adj = collections.defaultdict(set)
    for x, y in pairs:
        adj[x].add(y); adj[y].add(x)
    seen, out = set(), []
    for w in sorted(adj):
        if w in seen:
            continue
        stack, g = [w], []
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v); g.append(v); stack += sorted(adj[v])
        out.append(sorted(g))
    return sorted(out, key=lambda g: (-len(g), g))


def main():
    text_path, pairs_path, out_path = sys.argv[1:4]
    text = open(text_path, "rb").read()
    pairs = [(p["x"], p["y"]) for p in json.load(open(pairs_path))]
    words = sorted({w for p in pairs for w in p})
    col = {w: i for i, w in enumerate(words)}
    stories = text.split(b"<|endoftext|>")
    tok = re.compile(rb" ([a-z']+)(?![A-Za-z'])")
    C = np.zeros((len(stories), len(words)), np.int32)
    for i, s in enumerate(stories):
        for m in tok.finditer(s):
            j = col.get(m.group(1).decode())
            if j is not None:
                C[i, j] += 1
    sign = np.stack([np.sign(C[:, col[x]] - C[:, col[y]]) for x, y in pairs], 1)      # stories x pairs, in {-1, 0, 1}
    P = len(pairs)
    phi, n = np.full((P, P), np.nan), np.zeros((P, P), np.int64)
    for a in range(P):
        sa = sign[:, a]
        for b in range(a + 1, P):
            if set(pairs[a]) & set(pairs[b]):
                continue
            m = (sa != 0) & (sign[:, b] != 0)
            k = int(m.sum())
            n[a, b] = n[b, a] = k
            if k >= N_MIN and sa[m].std() > 0 and sign[m, b].std() > 0:
                phi[a, b] = phi[b, a] = float(np.corrcoef(sa[m], sign[m, b])[0, 1])
    groups = groups_of(pairs)
    of = {w: gi for gi, g in enumerate(groups) for w in g}
    gp = collections.defaultdict(list)
    for i, (x, y) in enumerate(pairs):
        gp[of[x]].append(i)
    scen = []
    for gi, g in enumerate(groups):
        scen.append({"scenario": "_".join(g[:3]) + (f"_and_{len(g) - 3}" if len(g) > 3 else ""), "words": g,
                     "pairs": [f"{pairs[i][0]}/{pairs[i][1]}" for i in gp[gi]]})
    joint = []
    for g in range(len(groups)):
        for h in range(g + 1, len(groups)):
            every = [(a, b) for a in gp[g] for b in gp[h]]
            cells = [(abs(phi[a, b]), int(n[a, b]), a, b) for a, b in every if not math.isnan(phi[a, b])]
            held = [c for c in cells if c[0] >= HELD and c[0] * math.sqrt(c[1]) >= Z_HELD]
            big = round(max([c[0] for c in cells] or [0.0]), 3)
            if held:
                top = max(held)
                kind, why = "held", {"phi": round(float(phi[top[2], top[3]]), 3), "stories": top[1],
                                     "by": [scen[g]["pairs"][gp[g].index(top[2])], scen[h]["pairs"][gp[h].index(top[3])]]}
            elif len(cells) == len(every) and all(c[0] + 2 / math.sqrt(c[1]) < HELD for c in cells):
                kind, why = "independent", {"admits_phi_up_to": round(max(c[0] + 2 / math.sqrt(c[1]) for c in cells), 3), "cells": len(cells)}
            else:
                kind, why = "undeclared", {"cells_counted": len(cells), "cells": len(every)}
            why["largest_phi"] = big
            joint.append({"a": scen[g]["scenario"], "b": scen[h]["scenario"], "is": kind, **why})
    with open(out_path, "w") as f:
        f.write('{"rule": {"held_phi": %s, "held_z": %s, "independent_upper_bound_below": %s, "stories_to_count": %d, "stories": %d},\n'
                % (HELD, Z_HELD, HELD, N_MIN, len(stories)))
        f.write('"scenarios": [\n' + ",\n".join(json.dumps(s) for s in scen) + "\n],\n")
        f.write('"joints": [\n' + ",\n".join(json.dumps(j) for j in joint) + "\n]}\n")
    k = collections.Counter(j["is"] for j in joint)
    print(len(scen), "scenarios;", dict(k), file=sys.stderr)
    v = phi[~np.isnan(phi)]
    print("phi cells", len(v) // 2, "|phi| median %.3f q90 %.3f q99 %.3f" % tuple(np.quantile(np.abs(v), [.5, .9, .99])), file=sys.stderr)


if __name__ == "__main__":
    main()
