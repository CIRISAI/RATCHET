#!/usr/bin/env python3
"""Fetch one Market 4 CI run into <dest> in the layout build_bundle.py reads: m4-frozen-cases/, m4-lane-N/m4-raw-<tag>/,
m4-lane-N/m4-traces-<tag>/, and only the reasoning_stream.jsonl of m4-lane-N/m4-agent-logs-<tag>/ (no console,
environment or server log is extracted). Older runs, whose artifacts are one per episode (m4-raw-<tag>,
m4-agent-logs-<tag>), are laid out under m4-lane-1/. Each zip is deleted as soon as it is read.

  python3 fetch_run.py <catalog.json> <run_id> <dest>        (catalog.json from catalog.py)"""
import json, os, subprocess, sys, zipfile, shutil
arts_f, rid, dest = sys.argv[1], sys.argv[2], sys.argv[3]
run = next(r for r in json.load(open(arts_f)) if str(r["run_id"]) == rid and r["battery"] == "m4")
os.makedirs(dest, exist_ok=True)
def want(path):
    p = path.split("/")
    if any(x.startswith("m4-raw-") for x in p) and path.endswith(".jsonl"): return True
    if any(x.startswith("m4-traces-") for x in p) and path.endswith(".json"): return True
    if path.endswith("reasoning_stream.jsonl"): return True
    if p[0] in ("run-manifest.json", "freeze-cases.jsonl"): return True
    return False
for a in run["artifacts"]:
    n = a["name"]
    if a.get("expired") or n.startswith("m4-server-wheel"): continue
    if n == "m4-frozen-cases": sub = "m4-frozen-cases"
    elif n.startswith("m4-lane-"): sub = n
    elif n.startswith("m4-raw-") or n.startswith("m4-agent-logs-") or n.startswith("m4-traces-"): sub = os.path.join("m4-lane-1", n)
    else: continue
    zp = os.path.join(dest, n + ".zip")
    with open(zp, "wb") as fh:
        r = subprocess.run(["gh", "api", f"repos/CIRISAI/RATCHET/actions/artifacts/{a['id']}/zip"], stdout=fh, stderr=subprocess.PIPE)
    if r.returncode:
        print(f"{rid} {n}: download failed: {r.stderr.decode()[:200]}", file=sys.stderr); os.remove(zp); continue
    with zipfile.ZipFile(zp) as z:
        for m in z.namelist():
            if m.endswith("/") or not want(m if sub.startswith("m4-lane-") and "/" not in sub or sub == "m4-frozen-cases" else n + "/" + m): continue
            if ".." in m.split("/") or m.startswith("/"): continue
            out = os.path.join(dest, sub, m)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(m) as src, open(out, "wb") as dst: shutil.copyfileobj(src, dst)
    os.remove(zp)
print(rid, "fetched")
