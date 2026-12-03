#!/usr/bin/env python3
"""Which fix sets make each Market4.tla invariant hold? Every subset of the model-level fixes, checked by TLC.

  TLA2TOOLS=... python3 fix_matrix.py   # writes tla/results/fix_matrix.json and prints the minimal sufficient sets

A fix set is sufficient for an invariant when TLC finds no violation with v2244's options narrowed by those fixes
(gen_tla.py's FIXES). Minimal: no proper subset is sufficient. Proved for the model (exhaustive over its states);
whether the engine changes realise the model's fixes is measured on the branch, not here.
"""
import itertools, json, os, re, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tla as G  # noqa: E402

INVS = ["Uptake", "NoOvergrant", "DeclineLive", "GrantHonoured", "AmendmentWritten"]
jar = os.environ["TLA2TOOLS"]
opts = {b["id"]: b for b in G.L.load(os.path.join(HERE, "h3ere-v2.24.4.m4"), "option")}
v2244 = {k: [v.strip() for v in opts[k]["v2244"].split("|")] for k in G.OPTS}
names = list(G.FIXES)
res = {}
for n in range(len(names) + 1):
    for sub in itertools.combinations(names, n):
        sets, rl, gate = dict(v2244), False, False
        for f in sub:
            ch, r, g = G.FIXES[f]
            sets.update(ch); rl |= r; gate |= g
        for inv in INVS:
            w = tempfile.mkdtemp()
            shutil.copy(os.path.join(HERE, "Market4.tla"), w)
            open(os.path.join(w, "c.cfg"), "w").write(G.cfg(sets, rl, gate) + f"INVARIANT {inv}\n")
            out = subprocess.run(["java", "-Xmx512m", "-cp", jar, "tlc2.TLC", "-config", "c.cfg", "-workers", "1", "Market4.tla"],
                                 cwd=w, capture_output=True, text=True).stdout
            shutil.rmtree(w)
            ok = "No error has been found" in out
            if not ok and "is violated" not in out:
                sys.exit(f"TLC error for {sub} {inv}:\n{out[-800:]}")
            res[(sub, inv)] = ok
json.dump([{"fixes": list(s), "invariant": i, "holds": v} for (s, i), v in res.items()],
          open(os.path.join(HERE, "tla/results/fix_matrix.json"), "w"), indent=1)
for inv in INVS:
    suff = [set(s) for (s, i), v in res.items() if i == inv and v]
    minimal = [s for s in suff if not any(t < s for t in suff)]
    print(f"{inv:17s} minimal sufficient fix sets: {[sorted(s) for s in minimal] or 'none'}")
