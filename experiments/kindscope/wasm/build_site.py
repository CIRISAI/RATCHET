#!/usr/bin/env python3
"""Build what the Kindscope page serves from this crate and the register: the WASM engine, the published model file
(unchanged bytes) with its licence, and hsl.json, the statements of the HSL register the page draws.
Usage: python3 build_site.py   (from anywhere; needs cargo with the wasm32-unknown-unknown target)"""
import hashlib, json, os, shutil, subprocess, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "docs", "kindscope", "workbench")
REG = os.path.join(ROOT, "experiments", "claims_registry", "hsl", "registry")
MODEL_SHA = "31729a9deb9160b045d399e2775c18972ab7ed7465eb8411b05eb801b3753521"

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

env = dict(os.environ, RUSTFLAGS="-C target-feature=+simd128")
subprocess.run(["cargo", "build", "--release", "--target", "wasm32-unknown-unknown"], cwd=HERE, env=env, check=True)
os.makedirs(OUT, exist_ok=True)
shutil.copyfile(os.path.join(HERE, "target", "wasm32-unknown-unknown", "release", "kindscope_engine.wasm"), os.path.join(OUT, "engine.wasm"))
model = os.path.join(HERE, "..", "vendor", "goldworm-v6", "model.safetensors")
assert sha(model) == MODEL_SHA, "the vendored model is not the published file"
shutil.copyfile(model, os.path.join(OUT, "model.safetensors"))
shutil.copyfile(os.path.join(HERE, "..", "vendor", "goldworm-v6", "LICENSE"), os.path.join(OUT, "LICENSE-goldworm.txt"))

GH = "https://github.com/CIRISAI/RATCHET/blob/master/"
thing = json.load(open(os.path.join(REG, "kindscope.goldworm.json")))
cut = json.load(open(os.path.join(REG, "kindscope.goldworm_forward.cut.json")))
stakes = []
for g in sorted(glob.glob(os.path.join(REG, "kindscope.stake.*.json"))):
    s = json.load(open(g))
    stakes.append(dict(id=s["id"], name=s["name"], plain=s["plain"], state=s["state"], frozen_at=s["frozen_at"],
                       holon=s["for"][0]["holon"], read=s["for"][0].get("read"),
                       branches=s["branches"], fired=s.get("read", {}).get("branches", []),
                       stake=GH + s["stake"]["path"], digest=s["stake"]["digest"]["value"],
                       result=(GH + s["read"]["evidence"][0]["path"]) if "read" in s else None,
                       quote=s["read"]["evidence"][0].get("quote") if "read" in s else None,
                       statement=GH + "experiments/claims_registry/hsl/registry/" + os.path.basename(g)))
# what the register holds for this page, by kind of statement, and the reference checker's answer on them
kinds = {}
for g in glob.glob(os.path.join(REG, "kindscope.*.json")):
    k = json.load(open(g)).get("statement", "thing")
    kinds[k] = kinds.get(k, 0) + 1
check = None
if os.environ.get("HOLONC"):
    a = json.loads(subprocess.run([sys.executable, os.path.join(REG, "..", "check.py"), "--json"], capture_output=True, text=True, check=True).stdout)
    mine = [r["answer"] for r in a["answers"] if r["id"].startswith("kindscope.")]
    check = dict(all=a["counts"], kindscope={w: mine.count(w) for w in ("holds", "pending", "fails")})
out = dict(register=dict(kinds=kinds, check=check), cut=dict(id=cut["id"], cycle=cut["cycles"][0]),
           thing=dict(id=thing["id"], name=thing["name"],
                      reads=[dict(id=r["id"], joint=r["joint"]["is"], readers=[dict(id=x["id"], reads=x["reads"], at=x.get("position", {}).get("at")) for x in r["readers"]]) for r in thing["reads"]]),
           stakes=stakes,
           files={n: sha(os.path.join(OUT, n)) for n in ("engine.wasm", "model.safetensors")})
json.dump(out, open(os.path.join(OUT, "hsl.json"), "w"), indent=1, ensure_ascii=False)

# READ-1's measured result, cut down to what the page draws (workbench/read1.js)
R1 = os.environ.get("KS_READ1", os.path.join(HERE, "..", "read1_result.json"))
if os.path.exists(R1):
    r = json.load(open(R1))
    arms_ = ["0.75", "0.5", "0.25", "0.1", "0.0", "remove"]
    cons = []
    for name, c in r["contrasts"].items():
        cells = {arm: {rk: {a: [c["map"]["cells"][f"{s}|{arm}|{rk}|{a if a == 'remove' else float(a)}"] for s in range(1, 13)]
                           for a in arms_} for rk in ("1", "4", "16")} for arm in "CL"}
        at = {arm: {"kept": A["rank1"]["0.0"]["own"], "ci": A["rank1"]["0.0"]["own_ci"], "ctrl_max": A["rank1"]["0.0"]["ctrl_max"],
                    "removed": A["rank1"]["remove"]["own"], "thing": A["thing"], "shadow": A["shadow"], "r_sat": A["r_sat"]}
              for arm, A in (c.get("at_site") or {}).items()}
        cons.append({"name": name, "site": c["site"], "n_w": c["n_w"], "C": round(c["C_score"], 3), "cells": cells, "at": at})
    # the second picture uses the reading made after the staked lines were scored: the share of swaps that give the
    # donor's answer (read1_posthoc.json). The staked measure scores a swap that only erases as about one half.
    ph = json.load(open(os.path.join(HERE, "..", "read1_posthoc.json")))["took_donor_answer"]
    T = ph["median_over_contrasts"]
    grid = lambda k: [[None if a == b else round(T[f"{a}>{b}"][k], 4) for b in range(1, 13)] for a in range(1, 13)]
    swap = {"identity": grid("identity"), "shift": grid("shift"), "turn": grid("turn"), "linear": grid("linear"), "random": grid("random_median"),
            "same": [ph["same_site"][str(s)] for s in range(1, 13)]}
    lines = {k: {kk: vv for kk, vv in v.items() if kk in ("holds", "counts_against")} for k, v in r["lines"].items() if k != "swap_table"}
    json.dump({"contrasts": cons, "swap": swap, "lines": lines, "status": r["status"]}, open(os.path.join(OUT, "read1.json"), "w"), separators=(",", ":"))
    print("read1.json", os.path.getsize(os.path.join(OUT, "read1.json")), "bytes,", len(cons), "contrasts")
# FOLD-2's measured result, cut down to what the page draws (workbench/fold.js)
F2 = os.environ.get("KS_FOLD2", os.path.join(HERE, "..", "fold2_result.json"))
if os.path.exists(F2):
    r = json.load(open(F2))
    keep = {k: r[k] for k in ("matrix", "patch", "turn", "own", "drop", "cells", "overlap", "lines", "entered", "pairs", "scenarios", "n_per_form", "windows")}
    F2B = os.path.join(HERE, "..", "fold2b_result.json")            # FOLD-2b: the swap with only the value varied
    if os.path.exists(F2B):
        b = json.load(open(F2B)); V = b["value_harm"]
        sg = lambda k: V[k]["sign"]["with_the_text"] / V[k]["sign"]["cells"]
        keep["b"] = {"sign": {k: sg(k) for k in ("q", "m", "drawn")}, "slope": {k: V[k]["sign"]["slope_median"] for k in ("q", "m", "drawn")},
                     "held_cells": V["m"]["sign"]["cells"], "value_q": V["q"]["median"], "value_m": V["m"]["median"],
                     "presence": b["presence"]["median"], "carried": b["carried"]["carried"], "scored": b["scored"], "lines": b["lines"]}
    json.dump(keep, open(os.path.join(OUT, "fold2.json"), "w"), separators=(",", ":"))
    print("fold2.json", os.path.getsize(os.path.join(OUT, "fold2.json")), "bytes,", r["scenarios"], "scenarios")
print("built", OUT, {k: v[:12] for k, v in out["files"].items()}, len(stakes), "stakes")
