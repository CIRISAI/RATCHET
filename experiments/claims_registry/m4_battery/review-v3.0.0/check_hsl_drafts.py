#!/usr/bin/env python3
"""Run the house register check (hsl/check.py, CIRISHolon's holonc.py) on a scratch copy of the register with this
review's draft stakes added. Nothing is written to the register.

  HOLONC=<CIRISHolon checkout>/standard/tools/holonc.py python3 check_hsl_drafts.py

It is hsl/check.py with one difference: the register directory is a temporary copy of hsl/registry plus
hsl-drafts/*.json. Paths still resolve against the RATCHET repository root, so a draft's stake file is the one in
hsl-drafts/. Prints the answer of each draft and check.py's summary line.
"""
import glob, importlib.util, json, os, pathlib, shutil, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
path = os.environ.get("HOLONC") or sys.exit("set HOLONC to CIRISHolon's standard/tools/holonc.py")
tmp = pathlib.Path(tempfile.mkdtemp(prefix="hsl-scratch-")) / "registry"
shutil.copytree(ROOT / "experiments/claims_registry/hsl/registry", tmp)
drafts = sorted(glob.glob(str(HERE / "hsl-drafts/*.json")))
for f in drafts:
    shutil.copy(f, tmp)
os.environ["HOLONC_REGISTRY_DIR"] = str(tmp)
spec = importlib.util.spec_from_file_location("holonc", path)
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
V = json.loads((h.STD / "vocabulary.json").read_text(encoding="utf-8"))
decls = h.load_registry(h.REGISTRY)
answers = h.compile_all(decls, V, ROOT, None, register=True, digests=h.file_digests(h.REGISTRY))
names = {os.path.basename(f) for f in drafts}
for r in answers:
    if r["label"] in names or r["answer"] == "fails":
        print(f"  {r['answer']:8} {r['label']}: " + "; ".join((r["why"] if r["answer"] == "fails" else r["waiting"]) or []))
n = {s: sum(1 for r in answers if r["answer"] == s) for s in ("holds", "pending", "fails")}
print(f"scratch register: {len(decls)} declarations ({len(drafts)} drafts added); {n['holds']} hold, {n['pending']} pending, {n['fails']} fail")
shutil.rmtree(tmp.parent)
sys.exit(1 if n["fails"] else 0)
