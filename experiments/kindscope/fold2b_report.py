#!/usr/bin/env python3
"""Score FOLD-2b from fold2b_raw.json. See PREREG_FOLD2B.md.

Usage: python3 fold2b_report.py <fold2b_raw.json> [result.json]"""
import json, sys
import numpy as np
from scipy.stats import spearmanr

CARRIED = 0.6           # the value is carried at the reader's places when it is read from the whole state at this AUC or more
NOISE_PCT = 95          # the bar for "above noise": this percentile of |one same-value set minus the other| over scored cells
MIN_MOVES = 30          # other-value swaps with a text prediction a cell needs for the sign and slope lines
SPANS = ("q", "m", "drawn")


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def rho(a, b):
    ok = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    if len(ok) < 10:
        return None
    return float(spearmanr([x for x, _ in ok], [y for _, y in ok])[0])


def report(raw):
    cells = raw["cells"]
    sc = [c for c in cells if c["scored"]]
    o = {"n_per_form": raw["n"], "donors": raw["k"], "entered": sum(p["entered"] for p in raw["pairs"]), "pairs": len(raw["pairs"]),
         "scenarios": len(raw["scenarios"]), "cells": len(cells), "scored": len(sc)}
    why = {}
    for c in cells:
        if not c["scored"]:
            why[c.get("why", "?")] = why.get(c.get("why", "?"), 0) + 1
    o["not_scored"] = why

    # the text alone, on each half
    both = [c for c in cells if c["text_joint"] != "undeclared" and c["text_joint_score"] != "undeclared"]
    o["text"] = {k: sum(c["text_joint"] == k for c in cells) for k in ("held", "independent", "undeclared")}
    o["text"]["scored"] = {k: sum(c["text_joint"] == k for c in sc) for k in ("held", "independent", "undeclared")}
    o["text"]["labelled_on_both_halves"] = len(both)
    o["text"]["same_label"] = sum(c["text_joint"] == c["text_joint_score"] for c in both)
    o["text"]["v_spearman_between_halves"] = rho([c["text_v"] for c in cells], [c["text_v_score"] for c in cells])
    o["text"]["story_joint_against_window_joint"] = {f"{a}->{b}": sum(c["story_joint"] == a and c["text_joint"] == b for c in cells)
                                                       for a in ("held", "independent", "undeclared") for b in ("held", "independent", "undeclared")}

    # is the value carried, and where
    rd = [c for c in sc if "auc" in c and c["auc"]["whole"] is not None]
    car = [c for c in rd if c["auc"]["whole"] >= CARRIED]
    not_car = [c for c in sc if c not in car]
    A = lambda cs, k: [c["auc"][k] for c in cs]
    share_q = [(c["auc"]["q"] - 0.5) / (c["auc"]["whole"] - 0.5) for c in car]
    share_d = [(c["auc"]["drawn"] - 0.5) / (c["auc"]["whole"] - 0.5) for c in car]
    o["carried"] = {"read": len(rd), "carried": len(car), "not_carried": len(not_car),
                    "auc_median": {k: med(A(rd, k)) for k in ("whole", "q", "m", "drawn", "shuffled", "own_direction")},
                    "carried_auc_median": {k: med(A(car, k)) for k in ("whole", "q", "m", "drawn", "shuffled", "own_direction")},
                    "q_share_median": med(share_q), "drawn_share_median": med(share_d),
                    "q_holds_half_or_more": sum(s >= 0.5 for s in share_q), "q_above_drawn": sum(c["auc"]["q"] > c["auc"]["drawn"] for c in car),
                    "q_at_least_0.6": sum(c["auc"]["q"] >= CARRIED for c in car),
                    "by_text": {k: [sum(c["text_joint"] == k for c in car), sum(c["text_joint"] == k for c in rd)] for k in ("held", "independent", "undeclared")},
                    "m_cos_q_median": med([c["m_cos_q"] for c in car]), "m_cos_own_median": med([c["m_cos_own"] for c in car]),
                    "m_cos_own_span_median": med([c["m_cos_own_span"] for c in car])}

    # the swap's own noise, and the value harm against it
    bar = {s: float(np.percentile([abs(c[s]["noise"]) for c in sc], NOISE_PCT)) for s in ("q", "m")} if sc else {}
    bar["drawn"] = bar.get("q")
    o["noise_bar"] = bar
    kinds = ("held", "independent", "undeclared")
    V = {}
    for s in SPANS:
        vh = lambda cs: [c[s]["value_harm"] for c in cs]
        v = {"median": med(vh(car)), "p90": float(np.percentile(vh(car), 90)) if car else None,
             "above_noise": sum(x > bar[s] for x in vh(car)), "below_minus_noise": sum(x < -bar[s] for x in vh(car)), "cells": len(car),
             "above_two_se": sum(c[s]["value_harm"] > 2 * c[s]["value_harm_se"] for c in car),
             "spearman_with_text_v": rho(vh(car), [c["text_v"] for c in car]),
             "spearman_with_obliqueness": rho(vh(car), [abs(c["overlap"]) * np.sqrt(2 * (1 - c["overlap"] ** 2)) for c in car]),
             "by_text": {}, "by_story": {}}
        for k in kinds:
            for key, field in (("by_text", "text_joint"), ("by_story", "story_joint")):
                cs = [c for c in car if c[field] == k]
                v[key][k] = {"cells": len(cs), "median": med(vh(cs)), "above_noise": sum(x > bar[s] for x in vh(cs)),
                             "below_minus_noise": sum(x < -bar[s] for x in vh(cs)),
                             "mean": float(np.mean(vh(cs))) if cs else None}
        # the sign and the size the text predicts
        tc = [c for c in car if c["text_joint"] == "held" and c[s]["text_moves"] >= MIN_MOVES and c[s]["signed_move"] is not None]
        v["sign"] = {"cells": len(tc), "with_the_text": sum(c[s]["signed_move"] > 0 for c in tc),
                     "slope_median": med([c[s]["text_slope"] for c in tc]), "slope_at_least_0.25": sum((c[s]["text_slope"] or 0) >= 0.25 for c in tc)}
        ti = [c for c in car if c["text_joint"] == "independent" and c[s]["text_moves"] >= MIN_MOVES and c[s]["signed_move"] is not None]
        v["sign_independent"] = {"cells": len(ti), "with_the_text": sum(c[s]["signed_move"] > 0 for c in ti)}
        V[s] = v
    o["value_harm"] = V
    o["value_harm_all_scored"] = {s: {"median": med([c[s]["value_harm"] for c in sc]), "above_noise": sum(c[s]["value_harm"] > bar[s] for c in sc), "cells": len(sc)} for s in SPANS}
    o["m_above_q"] = sum(c["m"]["value_harm"] > c["q"]["value_harm"] for c in car)

    # presence beside value
    pres = [c["presence_harm"] for c in sc]
    ab = [c for c in sc if "absence_harm" in c]
    o["presence"] = {"median": med(pres), "above_q_noise": sum(x > bar["q"] for x in pres) if sc else 0, "cells": len(sc),
                     "above_value_harm_q": sum(c["presence_harm"] > c["q"]["value_harm"] for c in sc),
                     "by_story": {k: med([c["presence_harm"] for c in sc if c["story_joint"] == k]) for k in kinds},
                     "by_text": {k: med([c["presence_harm"] for c in sc if c["text_joint"] == k]) for k in kinds},
                     "absence_cells": len(ab), "absence_median": med([c["absence_harm"] for c in ab]),
                     "absence_above_noise": sum(c["absence_harm"] > bar["q"] for c in ab) if sc else 0,
                     "same_value_swap_median": med([c["q"]["same1"] for c in sc]), "same_value_swap_m_median": med([c["m"]["same1"] for c in sc])}

    top = sorted(car, key=lambda c: -c["m"]["value_harm"])[:12]
    o["largest_value_harm_m"] = [[f"{c['pair']} <- {c['scenario']}", round(c["m"]["value_harm"], 4), c["text_joint"], round(c["text_v"] or 0, 3),
                                  None if c["m"]["text_slope"] is None else round(c["m"]["text_slope"], 2)] for c in top]
    o["not_carried_cells"] = [f"{c['pair']} <- {c['scenario']}" for c in not_car]
    o["gates"] = {"same_state_max_logit_change": raw["gate_same_state"], "shuffled_auc_median": o["carried"]["auc_median"]["shuffled"],
                  "text_same_label": [o["text"]["same_label"], o["text"]["labelled_on_both_halves"]]}
    g = o["gates"]
    g["hold"] = bool(g["same_state_max_logit_change"] <= 1e-4 and g["shuffled_auc_median"] is not None and 0.45 <= g["shuffled_auc_median"] <= 0.55
                     and g["text_same_label"][1] >= 100 and 10 * g["text_same_label"][0] >= 9 * g["text_same_label"][1])
    o["lines"] = lines(o)
    o["cells_table"] = [{"pair": c["pair"], "scenario": c["scenario"], "text": c["text_joint"], "story": c["story_joint"], "v": c["text_v"],
                         "n": c.get("n_recv"), "auc": c.get("auc"), "q": c["q"]["value_harm"], "m": c["m"]["value_harm"], "drawn": c["drawn"]["value_harm"],
                         "noise_q": c["q"]["noise"], "noise_m": c["m"]["noise"], "presence": c["presence_harm"], "absence": c.get("absence_harm"),
                         "slope_m": c["m"]["text_slope"], "slope_q": c["q"]["text_slope"]} for c in sc]
    return o


def lines(o):
    """One branch per line: True is `<line>.holds`, False `<line>.fails`, None not scored. Bars: PREREG_FOLD2B.md."""
    C, V, P = o["carried"], o["value_harm"], o["presence"]
    n, sc = C["carried"], o["scored"]
    if not n or not sc:
        return {}
    q, m, dr = V["q"], V["m"], V["drawn"]
    share = lambda d: d["above_noise"] / d["cells"]
    sign = lambda d: d["sign"]["with_the_text"] / d["sign"]["cells"]
    mh, mi, qi, di = m["by_text"]["held"], m["by_text"]["independent"], q["by_text"]["independent"], dr["by_text"]["independent"]
    sh, si = m["by_story"]["held"], m["by_story"]["independent"]
    held, ind = m["sign"]["cells"] > 0, mi["cells"] > 0
    r = {}
    r["c1"] = 2 * n >= sc
    r["c2"] = 2 * C["q_above_drawn"] > n and C["q_share_median"] >= 0.5
    r["p1"] = 3 * P["above_value_harm_q"] >= 2 * sc
    r["p2"] = 5 * P["absence_above_noise"] <= P["absence_cells"]
    r["q1"] = None if not held else q["sign"]["slope_median"] < 0.1
    r["m1"] = None if not held else m["sign"]["slope_median"] >= 0.1 and m["sign"]["slope_median"] >= 2 * q["sign"]["slope_median"]
    r["t1"] = None if not (held and ind) else (mh["median"] >= 2 * mi["median"] and share(mh) >= 1.5 * share(mi))
    r["t2"] = None if not held else 3 * m["sign"]["with_the_text"] >= 2 * m["sign"]["cells"]
    r["t3"] = None if not held else sign(m) >= sign(dr) + 0.05
    r["t4"] = None if not held else 10 * q["sign"]["with_the_text"] >= 6 * q["sign"]["cells"]
    r["f1"] = None if not ind else share(mi) <= share(di) + 0.05
    r["f2"] = None if not ind else share(qi) <= share(di) + 0.05
    r["f3"] = 2 * dr["above_noise"] <= 3 * dr["below_minus_noise"]
    r["s1"] = None if not (sh["cells"] and si["cells"]) else sh["median"] >= 1.5 * si["median"]
    r["o1"] = None if q["spearman_with_obliqueness"] is None else q["spearman_with_obliqueness"] >= 0.1
    return {k: (None if v is None else bool(v)) for k, v in r.items()}


if __name__ == "__main__":
    raw = json.load(open(sys.argv[1]))
    out = report(raw)
    if len(sys.argv) > 2:
        json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("cells_table", "not_carried_cells")}, indent=1))
