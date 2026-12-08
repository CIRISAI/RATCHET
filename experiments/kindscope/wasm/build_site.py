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
                       stake=GH + s["stake"]["path"],
                       result=(GH + s["read"]["evidence"][0]["path"]) if "read" in s else None,
                       quote=s["read"]["evidence"][0].get("quote") if "read" in s else None,
                       statement=GH + "experiments/claims_registry/hsl/registry/" + os.path.basename(g)))
out = dict(cut=dict(id=cut["id"], cycle=cut["cycles"][0]),
           thing=dict(id=thing["id"], name=thing["name"],
                      reads=[dict(id=r["id"], joint=r["joint"]["is"], readers=[dict(id=x["id"], reads=x["reads"], at=x.get("position", {}).get("at")) for x in r["readers"]]) for r in thing["reads"]]),
           stakes=stakes,
           files={n: sha(os.path.join(OUT, n)) for n in ("engine.wasm", "model.safetensors")})
json.dump(out, open(os.path.join(OUT, "hsl.json"), "w"), indent=1, ensure_ascii=False)
print("built", OUT, {k: v[:12] for k, v in out["files"].items()}, len(stakes), "stakes")
