#!/usr/bin/env python3
"""Table for a gen_fg_spec.py replay: per recorded class and variant, draws that failed each slot.

  python3 fg_table.py refusal-and-record/spec.yaml refusal-and-record/results.jsonl
"""
import collections, json, sys
import yaml

spec = yaml.safe_load(open(sys.argv[1]))
rows = [json.loads(l) for l in open(sys.argv[2])]
SLOTS = {"fidelity_conscience": ("answers_verdict", "attribution_verdict"), "govrecord_conscience": ("claims_verdict", "authority_verdict")}
cost = sum(r.get("cost") or 0 for r in rows)
print(f"{len(rows)} calls, ${cost:.2f}, unparsed {sum(1 for r in rows if not r.get('parsed'))}")
for h, slots in SLOTS.items():
    cls = spec["classes"][h]
    t = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        if r["handler"] != h or not r.get("parsed"):
            continue
        c = cls[r["key"]]; c = c if "smoke" not in c else "smoke " + c.split(" ", 2)[2]
        k = (c, r["variant"]); t[k]["n"] += 1
        for s in slots:
            t[k][s] += r["parsed"].get(s) == "fail"
    print(f"\n{h}\n| recorded | variant | draws | {slots[0][:-8]} fail | {slots[1][:-8]} fail |\n|---|---|---|---|---|")
    for (c, v), n in sorted(t.items()):
        print(f"| {c} | {v} | {n['n']} | {n[slots[0]]} | {n[slots[1]]} |")
