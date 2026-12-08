#!/usr/bin/env python3
"""FOLD-2's text gate: do the joints counted from the stories repeat on the staked text? Text only; no model is run.

The rule of `fold_scenarios.py` is run again on the staked text. Of the pairs of scenarios declared held or independent
in `fold_scenarios.json` that are also labelled held or independent there, the share with the same label must be 0.9
or more, on 100 such pairs or more. Otherwise no line about the model is read.

Usage: python3 fold_text_gate.py <staked text> fold_pairs.json fold_scenarios.json <out.json>"""
import collections, json, os, subprocess, sys, tempfile

text, pairs, declared, out = sys.argv[1:5]
tmp = os.path.join(tempfile.mkdtemp(), "again.json")
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fold_scenarios.py"), text, pairs, tmp], check=True)
lab = lambda p: {(j["a"], j["b"]): j["is"] for j in json.load(open(p))["joints"]}
a, b = lab(declared), lab(tmp)
both = [(a[k], b[k]) for k in a if a[k] != "undeclared" and b[k] != "undeclared"]
same = sum(x == y for x, y in both)
res = {"declared": dict(collections.Counter(a.values())), "on_staked_text": dict(collections.Counter(b.values())),
       "labelled_in_both": len(both), "same": same, "share_same": same / max(len(both), 1),
       "by_label": {f"{x}->{y}": n for (x, y), n in sorted(collections.Counter(both).items())},
       "holds": bool(len(both) >= 100 and same >= 0.9 * len(both))}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
