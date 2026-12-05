#!/usr/bin/env python3
"""Check RATCHET's HSL register with the reference compiler of CIRISHolon.

  HOLONC=<CIRISHolon checkout>/standard/tools/holonc.py python3 check.py [--json]

The compiler, its vocabulary and its checks are CIRISHolon's (`ciris/hsl/0`); nothing here adds a word or a
check. Two things differ from running holonc.py in CIRISHolon: the register is ./registry, and a `source`,
`evidence` or `row` path resolves against the RATCHET repository root. Exit 0 when nothing fails.
"""
import importlib.util, json, os, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # the RATCHET repository
path = os.environ.get("HOLONC")
if not path:
    sys.exit("set HOLONC to CIRISHolon's standard/tools/holonc.py")
os.environ["HOLONC_REGISTRY_DIR"] = str(HERE / "registry")
spec = importlib.util.spec_from_file_location("holonc", path)
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
commit = subprocess.run(["git", "-C", str(pathlib.Path(path).parent), "rev-parse", "--short=9", "HEAD"],
                        capture_output=True, text=True).stdout.strip() or "?"
V = json.loads((h.STD / "vocabulary.json").read_text(encoding="utf-8"))
decls = h.load_registry(h.REGISTRY)
answers = h.compile_all(decls, V, ROOT, None, register=True, digests=h.file_digests(h.REGISTRY))
n = {s: sum(1 for r in answers if r["answer"] == s) for s in ("holds", "pending", "fails")}
if "--json" in sys.argv:
    print(json.dumps({"holonc_commit": commit, "counts": n, "answers": [{k: r[k] for k in ("label", "id", "answer", "tokens", "why", "waiting")} for r in answers]}, indent=1))
else:
    for r in answers:
        if r["answer"] != "holds":
            print(f"  {r['answer']:8} {r['label']}: " + "; ".join(r["why"] if r["answer"] == "fails" else r["waiting"]))
    print(f"holonc {commit}: {len(decls)} declarations; {n['holds']} hold, {n['pending']} pending, {n['fails']} fail")
sys.exit(1 if n["fails"] else 0)
