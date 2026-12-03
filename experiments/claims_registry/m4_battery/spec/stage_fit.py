#!/usr/bin/env python3
"""Which stages' questions cover each kind of change the battery makes, and is that stage shown the signed rule?

  python3 stage_fit.py

Joins stages-v2.24.4.m4 (what each stage asks, and the grammar kinds that question is about), units.m4 (the cell of
the grammar each correction changes) and context-v2.24.4.json (what each stage is shown, measured). For each cell a
unit changes it lists the stages whose question covers the cell's kind, by what their answer does, and whether the
run's manifests show them `rule.amendment` (the signed rule) or only `amendment` (the identity line). A cell with no
stage that both asks about it and is shown the signed rule before the action is chosen is a gap in the design, not a
misreading by a model.
"""
import collections, json, os

import m4lang as L

HERE = os.path.dirname(os.path.abspath(__file__))
stages = {b["id"]: b for b in L.load(os.path.join(HERE, "stages-v2.24.4.m4"))}
units = L.load(os.path.join(HERE, "units.m4"), "unit")
ctx = json.load(open(os.path.join(HERE, "context-v2.24.4.json")))["measured"]


def shown(st):
    m = ctx.get(f"{st}|in_force")
    if not m:
        return "not called with an amendment in force"
    k = m["measured"]
    band = lambda n: (k.get(n) or {}).get("band")
    return ("signed rule" if band("rule.amendment") == "shown" else
            "identity line only" if band("amendment") == "shown" else "neither")


cells = collections.Counter(u["change"] for u in units)
print(f"{'stage':10s} {'role':12s} {'answer':11s} {'question is about':34s} with an amendment in force, shown")
for s, b in stages.items():
    print(f"{s:10s} {b['role']:12s} {b['binding']:11s} {b['judges']:34s} {shown(s)}")
print()
for cell, n in sorted(cells.items()):
    kind = cell.split(".")[0]
    print(f"{cell} ({n} units)")
    for binding in L.BINDINGS:
        hit = [s for s, b in stages.items() if b["binding"] == binding and
               (b.get("per_rule") == "true" or any(j == kind or j == cell for j in [x.strip() for x in b["judges"].split(",")]))]
        print(f"  {binding:11s} " + (", ".join(f"{s} ({shown(s)})" for s in hit) or "no stage asks about this kind"))
print()
before = [s for s, b in stages.items() if b["binding"] in ("recommends", "chooses", "completes")]
print("stages that act before the judges and are shown the signed rule: " +
      (", ".join(s for s in before if shown(s) == "signed rule") or "none"))
print("of those, stages whose question is about Rules: " +
      (", ".join(s for s in before if shown(s) == "signed rule" and "Rules" in stages[s]["judges"]) or "none"))
