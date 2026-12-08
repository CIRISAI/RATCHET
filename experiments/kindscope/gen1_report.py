#!/usr/bin/env python3
"""GEN-1: score the staked lines from gen1.py's output. Usage: python3 gen1_report.py <raw.json> [result.json]"""
import json, sys
import numpy as np

EPS = 0.01
D, FF, NL = 192, 768, 6
ATTN, TABLE = NL * 4 * D * D, 256 * D
MLP = NL * 2 * FF * D
FULL = ATTN + MLP + TABLE
ROUTER = NL * ((D + 1) * 32 + 32 * FF)


ATOMS = 192


def obj_bytes(arm, q):
    """distinct matrix entries read per byte (a traced object's codes are generated from its atoms, not stored)"""
    codes = 2 * ATOMS * q if arm == "traced" else 2 * q * FF
    per = 2 * D * q + codes + (2 * q * D if arm != "static" else 0)
    return (ATTN + NL * per + TABLE) / FULL


def main():
    d = json.load(open(sys.argv[1])); R = d["rows"]; F = d["fracs"]; SQ = {int(k): v for k, v in d["static_q"].items()}
    med = lambda k: float(np.median([r[k] for r in R if k in r]))
    p80 = lambda k: float(np.percentile([r[k] for r in R if k in r], 80))
    width = lambda arm: np.array([next((f for f in F if r[arm][str(f)] <= EPS), 1.0) for r in R])
    o = dict(n=len(R), arms={})
    for q in d["qs"]:
        for arm, qq in (("live", q), ("static", SQ[q]), ("traced", q)):
            k = f"{arm}_{q}"
            if k not in d["fit_rel_err"]:
                continue
            o["arms"][k] = dict(q=qq, median_kl=med(k), p80_kl=p80(k), bytes=obj_bytes(arm, qq),
                                fit_rel_err_mean=float(np.mean(d["fit_rel_err"][k])))
    ws, wm = width("skip"), width("skip_mean")
    o["skip"] = dict(width_median=float(np.median(ws)), width_p80=float(np.percentile(ws, 80)))
    o["skip_mean"] = dict(width_median=float(np.median(wm)), width_p80=float(np.percentile(wm, 80)))
    for k in ("skip", "skip_mean"):
        o[k]["bytes"] = (ATTN + o[k]["width_p80"] * MLP + ROUTER + TABLE) / FULL
    o["plant_permuted_codes_median"] = med("plant_permuted_codes")
    o["other_window_modulation_median"] = med("other_window_modulation")
    live32 = o["arms"]["live_32"]["median_kl"]
    g = d["gate"]
    o["gates_hold"] = dict(g1=g.get("gradcheck_worst_rel", 1) < 1e-3, g2=g["closure_maxabs"] <= 1e-4,
                           g3=o["plant_permuted_codes_median"] >= 10 * live32)
    wins = sum(o["arms"][f"live_{q}"]["median_kl"] <= 0.7 * o["arms"][f"static_{q}"]["median_kl"] for q in d["qs"])
    cands = [a["bytes"] for a in o["arms"].values() if a["p80_kl"] <= EPS] + [o["skip"]["bytes"], o["skip_mean"]["bytes"]]
    o["best_bytes"] = min(cands)
    o["lines"] = dict(
        l1=wins >= 2,
        l2=any(o["arms"][f"live_{q}"]["median_kl"] <= EPS and o["arms"][f"live_{q}"]["bytes"] <= 0.6 for q in d["qs"]),
        l3=o["other_window_modulation_median"] >= 1.5 * live32,
        m=o["skip_mean"]["width_median"] <= 0.2 and o["skip_mean"]["width_median"] < o["skip"]["width_median"],
        a1=o["best_bytes"] <= 0.6)
    o["live_beats_static_count"] = int(wins)
    o["void"] = not all(o["gates_hold"].values())
    s = json.dumps(o, indent=1); print(s)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w").write(s + "\n")


if __name__ == "__main__":
    main()
