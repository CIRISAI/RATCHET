#!/usr/bin/env python3
"""ABG-1: score the A/B. Usage: python3 abg_report.py <abg.json> <wasm_vs_native.json> <trace_vs_numpy.json> [result.json]"""
import json, sys

D, FF, NL, VOC, ATOMS = 192, 768, 6, 256, 192
ATTN, TABLE, MLP = NL * 4 * D * D, VOC * D, NL * 2 * FF * D
SQ = {16: 19, 32: 38, 64: 77}


def distinct(name):
    """distinct matrix entries read per byte (the core a phone would stream), by formula"""
    if name == "dense":
        return ATTN + MLP + TABLE
    arm, q = name.split("_")
    if arm in ("skip", "skipmean"):
        return None   # varies per byte; the decoder's own count is used
    q = SQ[int(q)] if arm == "static" else int(q)
    codes = 2 * ATOMS * q if arm == "traced" else 2 * q * FF
    return ATTN + TABLE + NL * (2 * D * q + codes + (2 * q * D if arm != "static" else 0))


def main():
    a = json.load(open(sys.argv[1])); wn = json.load(open(sys.argv[2])); tn = json.load(open(sys.argv[3]))
    dense = a["dense"]; arms = {k: v for k, v in a.items() if not k.startswith("_")}
    o = dict(arms={})
    for k, v in arms.items():
        dr = distinct(k) if k != "plant" else distinct("live_32")
        dr = v["reads_per_byte"] if dr is None else dr
        o["arms"][k] = dict(bpb=v["bpb"], d_bpb=v["bpb"] - dense["bpb"], distinct_reads=dr / distinct("dense"),
                            touched_reads=v["reads_per_byte"] / dense["reads_per_byte"],
                            warm=v["warm_ns_per_byte_median"] / dense["warm_ns_per_byte_median"],
                            cold=v["cold_ns_per_byte_median"] / dense["cold_ns_per_byte_median"])
    g = a["_gate_vs_numpy_maxabs"]
    obj_arms = [k for k in arms if k.startswith(("live_", "static_", "traced_")) or k in ("dense", "plant")]
    o["gates_hold"] = dict(
        g1=g["dense"] <= 1e-4,
        g2=all(g[k] <= 1e-4 for k in obj_arms) and all(g[k] <= 0.5 for k in ("skip_0.6", "skipmean_0.6")),
        g3=o["arms"]["plant"]["d_bpb"] >= 0.5,
        g4=wn["bit_differences"] == 0)
    A = o["arms"]
    objs = [k for k in A if k.startswith(("live_", "static_", "traced_", "skip"))]
    q1 = [k for k in objs if A[k]["d_bpb"] <= 0.05 and A[k]["distinct_reads"] <= 0.6]
    best = min(q1, key=lambda k: A[k]["cold"]) if q1 else None
    o["q1_arms"] = q1; o["q1_best"] = best
    o["lines"] = dict(
        q1=bool(q1),
        q2=any(A[k]["d_bpb"] <= 0.10 and A[k]["distinct_reads"] <= 0.4 for k in A if k.startswith("traced_")),
        s1=bool(best) and A[best]["cold"] <= 0.8,
        s2=A["traced_32"]["cold"] <= 1.0,
        l=sum(A[f"live_{q}"]["bpb"] <= A[f"static_{q}"]["bpb"] for q in (16, 32, 64)) >= 2,
        w=tn["max_abs_vs_numpy"] <= 1e-3)
    o["trace_engine"] = dict(wasm_vs_native=wn, vs_numpy=tn)
    o["void"] = not all(o["gates_hold"].values())
    s = json.dumps(o, indent=1); print(s)
    if len(sys.argv) > 4:
        open(sys.argv[4], "w").write(s + "\n")


if __name__ == "__main__":
    main()
