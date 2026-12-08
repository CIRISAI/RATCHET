#!/usr/bin/env python3
"""FOLD-2: score the run against the lines of PREREG_FOLD2.md. Reads fold2_raw.json and fold2_arrays.npz.

Usage: python3 fold2_report.py <outdir> [result.json] [text_gate.json]"""
import json, os, sys
import numpy as np

FROM = (3, 5, 7, 9)
KINDS = ("held", "independent", "undeclared")
DOSES = ("0.25", "0.5", "1.0")


def q(a, p):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(np.percentile(a, p)) if len(a) else None


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(rk(x), rk(y))[0, 1])


def main():
    d = sys.argv[1]
    R = json.load(open(os.path.join(d, "fold2_raw.json")))
    A = np.load(os.path.join(d, "fold2_arrays.npz"))
    rows = R["pairs"]; ent = [r for r in rows if r["entered"]]
    idx = [i for i, r in enumerate(rows) if r["entered"]]
    names = [s["scenario"] for s in R["scenarios"]]; ranks = [s["rank"] for s in R["scenarios"]]
    kind, phi, overlap = R["kind"], R["phi"], R["overlap"]; m = len(names); n = len(ent)
    sc_of = {s: g for g, s in enumerate(names)}
    chance = {tuple(int(v) for v in k.split(",")): v for k, v in R["chance_p99"].items()}
    out = {"entered": n, "pairs": len(rows), "scenarios": m, "total_rank": R["gram"]["total_rank"],
           "gram_smallest": R["gram"]["smallest"], "site": R["site"], "n_per_form": R["n_per_form"], "windows": R["windows"]}
    why = {}
    for r in rows:
        if not r["entered"]:
            why[r.get("why", "not run")] = why.get(r.get("why", "not run"), 0) + 1
    out["not_entered"] = why
    L = lambda r, k: r[k]["left"]
    nm = lambda r: f"{r['x']}/{r['y']}"

    # ---- gates
    g = R["gates"]
    erase = np.array([L(r, "erase_own_direction") for r in ent])
    iso_med = float(np.nanmedian(A["iso_left"][idx]))
    out["gates"] = {"zero_patch_max_logit_change": g["none_patch_max_logit_change"], "algebra_relative_error": g["algebra_relative_error"],
                    "random_span_left_median": iso_med, "own_erased_left_median": float(np.median(erase))}
    if len(sys.argv) > 3:
        out["gates"]["text"] = json.load(open(sys.argv[3]))
    out["gates"]["hold"] = bool(g["none_patch_max_logit_change"] <= 1e-4 and g["algebra_relative_error"] <= 1e-8 and 0.9 <= iso_med <= 1.1
                                and np.median(erase) < 0.5 and out["gates"].get("text", {}).get("holds", True))

    # ---- own direction, and how far the path to the two bytes is from linear
    keep = np.array([L(r, "keep_own_direction") for r in ent]); mir = np.array([L(r, "mirror_own_direction") for r in ent])
    a = keep + erase - 1                                   # zero if the contrast were linear in the state about the centre
    over = [i for i in range(n) if keep[i] > 1.2]
    top_a = set(np.argsort(-a)[:len(over)].tolist())
    out["own"] = {"kept_alone_median": float(np.median(keep)), "kept_alone_at_least_half": int((keep >= 0.5).sum()),
                  "erased_median": float(np.median(erase)), "mirror_median": float(np.median(mir)),
                  "mirror_below_zero": int((mir < 0).sum()), "mirror_at_most_minus_half": int((mir <= -0.5).sum()),
                  "excess_median": float(np.median(a)), "excess_at_least_0.1": int((a >= 0.1).sum()), "excess_p90": q(a, 90),
                  "mirror_minus_linear_median": float(np.median(mir - (1 - 2 * keep))),
                  "mirror_above_linear": int((mir > 1 - 2 * keep).sum()),
                  "kept_above_1.2": sorted(nm(ent[i]) for i in over), "of_them_among_largest_excess": len(top_a & set(over)),
                  "corr_kept_with_excess": float(np.corrcoef(keep, a)[0, 1])}

    # ---- scenario reads: drop a kind, whole and with the reader's own scenario's part taken out
    def drop(k):
        rs = [r for r in ent if r["rank_drop_" + k] > 0]
        if not rs:
            return {"pairs": 0}
        o = {"pairs": len(rs), "rank_median": q([r["rank_drop_" + k] for r in rs], 50)}
        for w in ("whole", "protected"):
            left = np.array([L(r, f"drop_{k}.{w}") for r in rs]); loss = np.array([r[f"drop_{k}.{w}"]["added_loss"] for r in rs])
            rl = np.array([r[f"rdrop_{k}.{w}"]["left"] for r in rs]); rloss = np.array([r[f"rdrop_{k}.{w}"]["added_loss"] for r in rs])
            o[w] = {"left_median": q(left, 50), "left_at_least_0.9": int((left >= 0.9).sum()), "left_under_0.8": int((left < 0.8).sum()),
                    "control_left_median": q(rl, 50), "left_under_every_control": int((left < rl.min(1)).sum()),
                    "left_at_or_above_control_median": int((left >= np.median(rl, 1)).sum()),
                    "added_loss_median": q(loss, 50), "control_added_loss_median": q(rloss, 50),
                    "loss_above_every_control": int((loss > rloss.max(1)).sum()),
                    "loss_at_or_under_control_median": int((loss <= np.median(rloss, 1)).sum()),
                    "named_under_0.8": sorted(nm(r) for r, v in zip(rs, left) if v < 0.8)}
        cost = np.array([L(r, f"drop_{k}.protected") - L(r, f"drop_{k}.whole") for r in rs])
        o["fold_cost_median"] = q(cost, 50); o["fold_cost_p90"] = q(cost, 90); o["fold_cost_at_least_0.1"] = int((cost >= 0.1).sum())
        return o
    out["drop"] = {k: drop(k) for k in KINDS}
    ks, kh = np.array([L(r, "keep_scenario") for r in ent]), np.array([L(r, "keep_scenario_and_held") for r in ent])
    out["keep"] = {"scenario_median": float(np.median(ks)), "scenario_and_held_median": float(np.median(kh)), "held_adds_in": int((kh > ks).sum())}

    # ---- cells: removal, and the swap (harm under variation)
    cell = {k: {x: [] for x in ("lost", "loud", "harm", "ctrl", "phi", "cos", "f", "above_chance", "harm_exact", "harm_sparse", "name")} for k in KINDS}
    for nn_, (i, r) in enumerate(zip(idx, ent)):
        h = sc_of[r["scenario"]]
        for g2 in range(m):
            if g2 == h:
                continue
            k = kind[h][g2]; c_ = overlap[h][g2]
            lost = abs(1 - A["left"][i, g2]); ctrl = np.abs(1 - A["rand_left"][i, ranks[g2]]).max()
            C = cell[k]
            C["lost"].append(lost); C["loud"].append(bool(lost >= 0.1 and lost > ctrl))
            C["harm"].append(A["swap_loss"][i, g2]); C["ctrl"].append(A["ctrl_swap_loss"][i, g2])
            C["phi"].append(phi[h][g2]); C["cos"].append(c_); C["f"].append(c_ * np.sqrt(2 * (1 - c_ * c_)))
            C["above_chance"].append(bool(c_ > chance[(ranks[h], ranks[g2])]))
            C["harm_exact"].append(A["swap_loss_exact"][i, g2]); C["harm_sparse"].append(A["swap_loss_sparse"][i, g2])
            C["name"].append(f"{nm(r)} <- {names[g2]}")
    out["cells"] = {}
    for k, C in cell.items():
        harm, ctrl = np.array(C["harm"]), np.array(C["ctrl"]); ab = np.array(C["above_chance"], bool)
        net = harm - ctrl
        o = {"cells": len(harm), "loud": int(sum(C["loud"])), "loud_share": float(np.mean(C["loud"])) if len(harm) else None,
             "lost_median": q(C["lost"], 50), "lost_p90": q(C["lost"], 90),
             "swap_harm_median": q(harm, 50), "swap_harm_p90": q(harm, 90), "control_swap_harm_median": q(ctrl, 50), "control_swap_harm_p90": q(ctrl, 90),
             "net_harm_median": q(net, 50), "net_harm_p90": q(net, 90), "net_harm_at_least_0.05": int((net >= 0.05).sum()),
             "harm_above_control": int((harm > ctrl).sum()),
             "cells_above_chance_overlap": int(ab.sum()),
             "net_harm_median_above_chance": q(net[ab], 50), "net_harm_median_at_chance": q(net[~ab], 50),
             "share_of_positive_net_harm_in_cells_above_chance": float(np.clip(net[ab], 0, None).sum() / max(np.clip(net, 0, None).sum(), 1e-12)) if len(net) else None,
             "spearman_harm_with_oblique": spearman(harm, C["f"]), "spearman_net_harm_with_oblique": spearman(net, C["f"]),
             "spearman_lost_with_phi": spearman(C["lost"], C["phi"]), "spearman_harm_with_phi": spearman(harm, C["phi"]),
             "spearman_harm_with_cos": spearman(harm, C["cos"])}
        if k == "independent" and len(harm):
            he, hs = np.array(C["harm_exact"]), np.array(C["harm_sparse"])
            o["harm_under_exact_median"] = q(he, 50); o["harm_under_sparse_median"] = q(hs, 50)
            o["harm_lower_under_exact"] = int((he < harm).sum()); o["harm_lower_under_sparse"] = int((hs < harm).sum())
            o["above_chance_harm_before_exact_sparse"] = [q(harm[ab], 50), q(he[ab], 50), q(hs[ab], 50)]
            o["above_chance_harm_lower_under_sparse"] = int((hs[ab] < harm[ab]).sum())
            top = np.argsort(-net)[:12]
            o["largest_net_harm"] = [[C["name"][t], round(float(net[t]), 4), round(float(C["cos"][t]), 3)] for t in top]
        out["cells"][k] = o

    # ---- patches
    pr = R["price"]
    def patch(k):
        o = {"largest_singular": R["patch"][k + "_singular"][0], "turned_prices": [pr[f"{k}_turned{i}"]["added_loss"] for i in range(5)]}
        for t in (DOSES if k != "first" else ("1.0",)):
            own = np.array([L(r, f"patch.{k}@{t}") for r in ent])
            o[t] = {"price": pr[f"{k}@{t}"]["added_loss"], "price_ci95": pr[f"{k}@{t}"]["ci95"],
                    "own_left_median": float(np.median(own)), "own_left_at_least_0.8": int((own >= 0.8).sum()),
                    "own_added_loss_median": float(np.median([r[f"patch.{k}@{t}"]["added_loss"] for r in ent]))}
        o["price_under_every_turn"] = bool(o["1.0"]["price"] < min(o["turned_prices"]))
        o["price_above_every_turn"] = bool(o["1.0"]["price"] > max(o["turned_prices"]))
        return o
    out["patch"] = {"base_loss": pr["base_loss"], "exact": patch("exact"), "sparse": patch("sparse"), "first": patch("first"),
                    "sparse_blocks": R["patch"]["sparse_blocks"]}

    # ---- the turn, on pairs the rotation was not fitted on
    out["turn"] = {}
    for s in FROM:
        pl = np.array([L(r, f"turn.{s}.plain") for r in ent]); tu = np.array([L(r, f"turn.{s}.turned") for r in ent])
        sh = np.array([L(r, f"turn.{s}.shuffled") for r in ent])
        out["turn"][str(s + 1)] = {"plain_median": float(np.median(pl)), "turned_median": float(np.median(tu)), "shuffled_median": float(np.median(sh)),
                                   "turned_above_plain": int((tu > pl).sum()), "turned_at_least_half": int((tu >= 0.5).sum()),
                                   "plain_at_least_half": int((pl >= 0.5).sum()),
                                   "cos_plain_median": float(np.median([r[f"cos.{s}.plain"] for r in ent])),
                                   "cos_turned_median": float(np.median([r[f"cos.{s}.turned"] for r in ent]))}

    # ---- geometry
    out["overlap"] = {}
    for k in KINDS:
        v = [overlap[a][b] for a in range(m) for b in range(a + 1, m) if kind[a][b] == k]
        ab = [overlap[a][b] > chance[(ranks[a], ranks[b])] for a in range(m) for b in range(a + 1, m) if kind[a][b] == k]
        out["overlap"][k] = {"scenario_pairs": len(v), "median": q(v, 50), "p90": q(v, 90), "largest": max(v) if v else None, "above_chance": int(sum(ab))}

    # ---- the matrix the page draws: reader scenario (row) by other scenario (column), the median over the row's pairs
    def med(key, h, g2):
        v = [A[key][i, g2] for i, r in zip(idx, ent) if sc_of[r["scenario"]] == h]
        v = [x for x in v if np.isfinite(x)]
        return round(float(np.median(v)), 4) if v else None
    out["matrix"] = {
        "scenarios": [{"name": s_["scenario"], "rank": s_["rank"], "pairs": s_["pairs"],
                       "kept_alone": round(float(np.median([L(r, "keep_scenario") for r in ent if r["scenario"] == s_["scenario"]])), 3),
                       "drop": {k: {"left": q([L(r, f"drop_{k}.whole") for r in ent if r["scenario"] == s_["scenario"] and r["rank_drop_" + k]], 50),
                                    "control": q([x for r in ent if r["scenario"] == s_["scenario"] and r["rank_drop_" + k]
                                                  for x in r[f"rdrop_{k}.whole"]["left"]], 50),
                                    "rank": q([r["rank_drop_" + k] for r in ent if r["scenario"] == s_["scenario"]], 50)} for k in KINDS},
                       "turn": {str(f + 1): [q([L(r, f"turn.{f}.{k}") for r in ent if r["scenario"] == s_["scenario"]], 50)
                                             for k in ("plain", "turned", "shuffled")] for f in FROM}}
                      for s_ in R["scenarios"]],
        "kind": kind, "phi": phi, "overlap": [[round(x, 3) for x in row] for row in overlap],
        "above_chance": [[bool(a_ != b_ and overlap[a_][b_] > chance[(ranks[a_], ranks[b_])]) for b_ in range(m)] for a_ in range(m)],
        "left": [[None if a_ == b_ else med("left", a_, b_) for b_ in range(m)] for a_ in range(m)],
        "swap_harm": [[None if a_ == b_ else med("swap_loss", a_, b_) for b_ in range(m)] for a_ in range(m)],
        "control_swap_harm": [[None if a_ == b_ else med("ctrl_swap_loss", a_, b_) for b_ in range(m)] for a_ in range(m)],
        "pairs": [{"pair": nm(r), "scenario": r["scenario"], "kept": round(L(r, "keep_own_direction"), 3),
                   "erased": round(L(r, "erase_own_direction"), 3), "mirror": round(L(r, "mirror_own_direction"), 3),
                   "turn": {str(s_ + 1): [round(L(r, f"turn.{s_}.{k}"), 3) for k in ("plain", "turned", "shuffled")] for s_ in FROM}}
                  for r in ent]}

    out["lines"] = lines(out, n)
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, "fold2_result.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps(out, indent=1))


def lines(o, n):
    """One branch per line: True is the branch `<line>.holds` of the register, False `<line>.fails`, None not scored."""
    D, C, P, T, own, keep = o["drop"], o["cells"], o["patch"], o["turn"], o["own"], o["keep"]
    ind, held = D["independent"], D["held"]
    Ci, Ch = C["independent"], C["held"]
    third = lambda k, m: 3 * k >= m
    r = {}
    r["s1"] = o["entered"] >= 60
    r["n1"] = own["corr_kept_with_excess"] >= 0.5 and third(own["excess_at_least_0.1"], n)
    r["m1"] = 10 * own["mirror_below_zero"] >= 9 * n and 2 * own["mirror_at_most_minus_half"] >= n
    r["m2"] = 10 * own["mirror_above_linear"] >= 6 * n
    r["k1"] = 2 * keep["held_adds_in"] >= n
    r["d1"] = None if not ind["pairs"] else (ind["whole"]["left_median"] >= ind["whole"]["control_left_median"] - 0.05
                                             and 4 * ind["whole"]["left_under_every_control"] <= ind["pairs"])
    r["d2"] = None if not held["pairs"] else (held["whole"]["left_median"] <= held["whole"]["control_left_median"] - 0.05
                                              and third(held["whole"]["left_under_every_control"], held["pairs"]))
    r["d3"] = None if not ind["pairs"] else third(ind["fold_cost_at_least_0.1"], ind["pairs"])
    r["x1"] = None if not (Ci["cells"] and Ch["cells"]) else Ch["net_harm_median"] >= 1.5 * Ci["net_harm_median"]
    r["x2"] = None if Ch["spearman_lost_with_phi"] is None else Ch["spearman_lost_with_phi"] >= 0.1
    r["f1"] = None if Ci["spearman_net_harm_with_oblique"] is None else Ci["spearman_net_harm_with_oblique"] >= 0.1
    r["f2"] = None if not Ci["cells"] else Ci["share_of_positive_net_harm_in_cells_above_chance"] >= 0.5
    r["f3"] = None if not Ci["cells"] else 10 * Ci["net_harm_at_least_0.05"] <= Ci["cells"]
    r["p1"] = P["exact"]["1.0"]["price"] >= min(P["exact"]["turned_prices"])
    r["p2"] = None if not P["sparse_blocks"] else P["sparse"]["1.0"]["price"] < min(P["sparse"]["turned_prices"])
    r["p3"] = None if not Ci["cells"] else 2 * Ci["harm_lower_under_exact"] >= Ci["cells"]
    r["t1"] = all(3 * T[str(s + 1)]["turned_above_plain"] >= 2 * n and T[str(s + 1)]["shuffled_median"] < 0.1 for s in FROM)
    r["t2"] = all(3 * T[str(s + 1)]["turned_at_least_half"] < n for s in FROM[:3])
    return {k: (None if v is None else bool(v)) for k, v in r.items()}


if __name__ == "__main__":
    main()
