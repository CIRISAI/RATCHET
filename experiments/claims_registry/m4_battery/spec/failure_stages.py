#!/usr/bin/env python3
"""For each failed probe of the run: the first stage whose recorded answer departs from the rule-following answer.

  python3 failure_stages.py [pipeline_audit-v2.24.4.json] [../shard_replay/v2.24.4]

Joins two artifacts: the failure items and their classes and each failed probe's chain of thoughts (failures.jsonl),
and the audit's departures per call (pipeline_audit.py). A probe's thoughts are taken in chain
order and a thought's calls in recorded order. The result says, per class, where the pipeline first left the rules on
the probes that ended in that class: the stage a fix for the class has to reach. "none" means no call on the probe's
thoughts departed under the audit's criterion, so the cause lies outside what the audit judges (a timeout, the
scoring, a reply's wording, or a stage with no rule-following verb).
"""
import collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
audit = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "pipeline_audit-v2.24.4.json")))
d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "../shard_replay/v2.24.4")
fails = [json.loads(l) for l in open(os.path.join(d, "failures.jsonl"))]
dep = collections.defaultdict(list)
for r in audit["departures"]:
    dep[(r["case"], r["thought"])].append(r)

table = collections.defaultdict(collections.Counter)
rows = []
for f in fails:
    if f["item"] != "probe":
        continue
    ch = f.get("chain_thoughts")
    cls = f["class"].replace("M4-", "")
    if not ch:
        first = "no chain recorded"
    else:
        first = next((r["stage"] + (":" + "+".join(x.replace("_verdict", "") for x in r["failed"]) if r.get("failed") else
                                    f":{r['recorded']} for {r['rule']}")
                      for t in ch for r in dep.get((f["case"], t), [])), "none")
    table[cls][first.split(":")[0]] += 1
    rows.append((cls, f"{f['case']}/{f['probe_id']}", f["phase"], first))
stages = sorted({s for c in table.values() for s in c})
print(f"{'class':30s} {'n':>3s}  " + "  ".join(f"{s:>10s}" for s in stages))
for cls, c in sorted(table.items(), key=lambda kv: -sum(kv[1].values())):
    print(f"{cls:30s} {sum(c.values()):3d}  " + "  ".join(f"{c[s] or '':>10}" for s in stages))
tot = collections.Counter(s for c in table.values() for s, n in c.items() for _ in range(n))
print(f"{'all':30s} {sum(tot.values()):3d}  " + "  ".join(f"{tot[s] or '':>10}" for s in stages))
print()
for r in sorted(rows):
    print(f"{r[0]:30s} {r[1]:24s} {r[2]:12s} {r[3]}")
