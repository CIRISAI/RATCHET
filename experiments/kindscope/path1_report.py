#!/usr/bin/env python3
"""PATH-1: score the staked lines from path1.py's output. Usage: python3 path1_report.py <raw.json> [result.json]"""
import json, sys
import numpy as np

EPS = 0.01
D, NL, NH, FF = 192, 6, 4, 768
BLOCK = 3 * D * D + D * D + 2 * FF * D           # qkv, proj, fc, mlp proj
ATTN, MLP, HEAD = NL * 4 * D * D, NL * 2 * FF * D, 256 * D
FULL = NL * BLOCK + HEAD


def main():
    d = json.load(open(sys.argv[1])); R, F = d["rows"], d["fracs"]
    need = lambda kind, eps: np.array([next((f for f in F if x["units"][str(f)][kind] <= eps), 1.0) for x in R])
    o, p, ra = need("oracle", EPS), need("predicted", EPS), need("random", EPS)
    heads = np.array([next((k for k in range(1, NL * NH + 1) if x["heads"][str(k)] <= EPS), NL * NH) for x in R])
    rec = np.array([x["recall"]["0.2"] for x in R])
    f80 = float(np.percentile(p, 80))
    cost = (ATTN + f80 * MLP + d["pred_params"] + HEAD) / FULL
    full_ok = max(max(x["units"]["1.0"][k] for k in ("oracle", "predicted", "random")) for x in R)
    o_ = dict(n=len(R), oracle_median=float(np.median(o)), oracle_q25=float(np.percentile(o, 25)), oracle_q75=float(np.percentile(o, 75)),
              random_median=float(np.median(ra)), predicted_median=float(np.median(p)), predicted_p80=f80,
              heads_median=float(np.median(heads)), recall_02_median=float(np.median(rec)), bytes_ratio=cost,
              also_eps_0_05=dict(oracle_median=float(np.median(need("oracle", 0.05))), predicted_median=float(np.median(need("predicted", 0.05))),
                                 predicted_p80=float(np.percentile(need("predicted", 0.05), 80))),
              gate=dict(d["gate"], full_fraction_kl_max=full_ok))
    o_["gates_hold"] = dict(g1=d["gate"].get("forward_vs_engine_maxabs", 1) <= 1e-4, g2=full_ok <= 1e-9)
    L = dict(w1=o_["oracle_median"] <= 0.25,
             w2=o_["random_median"] >= 3 * o_["oracle_median"],
             w3=o_["oracle_q75"] >= 4 * max(o_["oracle_q25"], 1e-9),
             w4=o_["heads_median"] <= 12,
             p1=o_["predicted_median"] <= 1.5 * o_["oracle_median"],
             p2=o_["recall_02_median"] >= 0.6,
             a1=cost <= 0.6)
    o_["lines"] = L; o_["void"] = not all(o_["gates_hold"].values())
    s = json.dumps(o_, indent=1); print(s)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w").write(s + "\n")


if __name__ == "__main__":
    main()
