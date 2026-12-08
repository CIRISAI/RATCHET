#!/usr/bin/env python3
"""ORIGIN-1: credit each structure to a source, and score the staked lines.

Usage: python3 origin_report.py <origin_sources.json> <measures.json> [result.json]

The rule (PREREG_ORIGIN1.md, "Crediting a structure"): for a measure, take each condition's mean over its seeds.
The full gain is full minus init. The seed spread is the largest difference between two seeds of one trained
condition. A structure is MADE BY TRAINING when its full gain exceeds twice the spread; otherwise it is credited to
"architecture and starting weights" if init already sits within twice the spread of full, and is "not resolved"
if neither. A structure made by training is credited to the first condition on the ladder whose gain is at least
half the full gain, with the same sign. The same rule reads any ladder origin_sources.json declares.
"""
import json, sys
import numpy as np

MEASURES = ("w_channel", "w_channel_b0", "w_resid", "a_dim", "a_top")


def means(M, cond, key):
    v = [r[key] for r in M.values() if r["condition"] == cond]
    return float(np.mean(v)) if v else None, v


def credit(M, ladder, key):
    init, _ = means(M, "init", key)
    full, _ = means(M, ladder[-1], key)
    spread = max((abs(v[0] - v[1]) for c in set(r["condition"] for r in M.values()) if c not in ("init", "reference")
                  for v in [means(M, c, key)[1]] if len(v) >= 2), default=0.0)
    gains = {c: (means(M, c, key)[0] - init) if means(M, c, key)[0] is not None else None for c in ladder[1:]}
    G = full - init
    out = dict(init=init, full=full, gain=G, spread=spread, gains=gains)
    if abs(G) <= 2 * spread:
        out["credit"] = "init" if abs(init - full) <= 2 * spread else "not resolved"
        return out
    for c in ladder[1:]:
        g = gains[c]
        if g is not None and g * G > 0 and abs(g) >= 0.5 * abs(G):
            out["credit"] = c
            return out
    out["credit"] = ladder[-1]
    return out


def agreement(M, C, ladder):
    """How much of the agreement between two story-trained models each rung's models already reach."""
    full = sorted(k for k, r in M.items() if r["condition"] == ladder[-1])
    within = C[full[0]][full[1]]
    out = dict(full_vs_full=within)
    for c in ladder[:-1]:
        other = sorted(k for k, r in M.items() if r["condition"] == c)
        cross = [C[a][b] for a in full for b in other]   # every start is its own draw, so no pair shares weights
        out[c] = float(np.mean(cross)) if cross else None
    return out


def main():
    S = json.load(open(sys.argv[1])); R = json.load(open(sys.argv[2]))
    M, C, G = R["models"], R["cka"], R["gates"]
    ladder = S["ladder"]
    cr = {k: credit(M, ladder, k) for k in MEASURES}
    ag = agreement(M, C, ladder)
    wide, _ = means(M, "full_wide", "w_channel")
    full_bpb = [r["bpb"] for r in M.values() if r["condition"] == ladder[-1]]
    rank = {c: i for i, c in enumerate(ladder)}
    o = dict(credits={k: v["credit"] for k, v in cr.items()}, detail=cr, agreement=ag, gates=G,
             full_wide_w_channel=wide, full_bpb=full_bpb,
             reference=M.get("goldworm"))
    gate = dict(
        g1=all(r.get("gradcheck", 0) < 0.01 for r in M.values()),
        g2=max(full_bpb) < 3.0,
        g3=G["plant_w_channel"] >= 0.3 and G["null_p95"] < 0.1,
        g4=abs(means(M, "init", "w_channel")[0]) < 0.1)
    o["gates_hold"] = gate
    L = {}
    L["l1"] = cr["w_channel"]["gain"] >= 0.2 and cr["w_channel"]["credit"] not in ("init", "not resolved")
    L["l2"] = cr["w_channel"]["credit"] == "noise"
    L["l3"] = cr["w_channel"]["credit"] in ("noise", "unigram")
    L["l4"] = wide is not None and wide <= cr["w_channel"]["full"] - 0.1
    L["l5"] = cr["w_resid"]["credit"] not in (ladder[-1], "not resolved")
    L["l6"] = cr["a_top"]["credit"] in ("init", "noise", "unigram")
    L["l7"] = (ag["full_vs_full"] - ag["noise"]) >= 0.5 * ag["full_vs_full"]
    L["l8"] = ag["wordshuf"] >= 0.8 * ag["full_vs_full"]
    ref = M.get("goldworm")
    L["l9"] = ref is not None and abs(ref["w_channel"] - cr["w_channel"]["full"]) <= 0.15
    o["lines"] = L
    o["void"] = not all(gate.values())
    s = json.dumps(o, indent=1)
    print(s)
    if len(sys.argv) > 3:
        open(sys.argv[3], "w").write(s + "\n")


if __name__ == "__main__":
    main()
