#!/usr/bin/env python3
"""PATH-2: score the staked lines from path2.py's output. Usage: python3 path2_report.py <raw.json> [result.json]"""
import json, sys
import numpy as np

EPS = 0.01
D, FF = 1024, 3584
LIN = (6144 + 2048 + 16 + 16) * D + D * 2048          # one Gated DeltaNet layer's projections
FULLA = (4096 + 512 + 512) * D + D * 2048             # one full-attention layer's projections
ATTN = 18 * LIN + 6 * FULLA
MLP = 24 * 3 * FF * D
TABLE = 248320 * D
ALL = ATTN + MLP + TABLE


def main():
    d = json.load(open(sys.argv[1])); R, F = d["rows"], d["fracs"]
    need = lambda part, kind, eps: np.array([next((f for f in F if (x[part][str(f)][kind] if kind else x[part][str(f)]) <= eps), 1.0) for x in R])
    o, p, ra = need("units", "oracle", EPS), need("units", "predicted", EPS), need("units", "random", EPS)
    heads = need("heads", None, EPS)
    rec = np.array([x["recall"]["0.2"] for x in R])
    f80 = float(np.percentile(p, 80))
    mlp_read = f80 * MLP + d["pred_params"]
    keep_all = max(max(x["units"]["1.0"].values()) for x in R)
    o_ = dict(n=len(R), oracle_median=float(np.median(o)), oracle_q25=float(np.percentile(o, 25)), oracle_q75=float(np.percentile(o, 75)),
              random_median=float(np.median(ra)), predicted_median=float(np.median(p)), predicted_p80=f80,
              heads_median=float(np.median(heads)), recall_02_median=float(np.median(rec)),
              bytes_ratio=(ATTN + mlp_read + TABLE) / ALL, bytes_ratio_without_table=(ATTN + mlp_read) / (ATTN + MLP),
              params=dict(attn=ATTN, mlp=MLP, table=TABLE, predictor=d["pred_params"]),
              also_eps_0_05=dict(oracle_median=float(np.median(need("units", "oracle", 0.05))),
                                 predicted_median=float(np.median(need("units", "predicted", 0.05))),
                                 predicted_p80=float(np.percentile(need("units", "predicted", 0.05), 80))),
              gate=dict(d["gate"], keep_all_kl_max=keep_all))
    g = d["gate"]
    o_["gates_hold"] = dict(g1=bool(g.get("reference_top1_all")) and g.get("reference_logit_maxabs", 1) <= 1e-3 and g.get("last_vs_full_maxabs", 1) <= 1e-3,
                            g2=keep_all <= 1e-6)
    o_["lines"] = dict(w1=o_["oracle_median"] <= 0.25,
                       w2=o_["random_median"] >= 3 * o_["oracle_median"],
                       w3=o_["oracle_q75"] >= 4 * max(o_["oracle_q25"], 1e-9),
                       w4=o_["heads_median"] <= 0.5,
                       w5=o_["also_eps_0_05"]["oracle_median"] <= 0.3,
                       p1=o_["predicted_median"] <= 1.5 * o_["oracle_median"],
                       p2=o_["recall_02_median"] >= 0.6,
                       a1=o_["bytes_ratio_without_table"] <= 0.6)
    o_["void"] = not all(o_["gates_hold"].values())
    s = json.dumps(o_, indent=1); print(s)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w").write(s + "\n")


if __name__ == "__main__":
    main()
