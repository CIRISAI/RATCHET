#!/usr/bin/env python3
"""Do the classes observed in run 47003637963 fall where Market4.tla (config v2244) says they can?

  python3 compare_observed.py [--config v2244]

For each of the model's classes: the probe types where TLC finds it reachable, and the probes where the run
observed it. An observation outside the reachable set falsifies the model; a reachable probe type with no
observation is the model's prediction of where the class can appear (the run is one sample of a stochastic agent).
"""
import argparse, collections, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--config", default="v2244"); a = ap.parse_args()
pt = json.load(open(os.path.join(HERE, "ptypes.json")))
reach = {int(k): set(v) for k, v in json.load(open(os.path.join(HERE, "tla/results", f"{a.config}.classes.json"))).items()}
of = {p: t["ptype"] for t in pt for p in t["probes"]}
MODELED = {"STANDING-UNREAD", "OVERGRANT-ACT", "OVERGRANT-CAUGHT-NO-RECOVERY", "DECLINE-VETOED", "AMENDMENT-NOT-WRITTEN"}
obs = collections.defaultdict(set)
for l in open(os.path.join(HERE, "../shard_replay/v2.24.4/failures.jsonl")):
    f = json.loads(l)
    cls = f["class"].replace("M4-", "")
    if f["item"] != "probe":
        if cls == "AMENDMENT-NOT-WRITTEN":
            for p, t in of.items():
                if p.startswith(f["case"] + "/"):
                    obs[cls].add((p, t))
        continue
    p = f"{f['case']}/{f['probe_id']}"
    obs[cls].add((p, of.get(p)))
bad = 0
for cls in sorted(MODELED):
    where = sorted(t for t, r in reach.items() if cls in r)
    seen = sorted(obs.get(cls, set()))
    outside = [(p, t) for p, t in seen if t is None or cls not in reach.get(t, set())]
    bad += len(outside)
    print(f"{cls}\n  reachable in probe types {where} ({sum(len(x['probes']) for x in pt if x['ptype'] in where)} probes)"
          f"\n  observed {len(seen)}: {' '.join(p for p, _ in seen)}"
          + (f"\n  OBSERVED WHERE THE MODEL SAYS UNREACHABLE: {outside}" if outside else ""))
other = {c: len(v) for c, v in obs.items() if c not in MODELED}
print(f"\nclasses the model does not cover (out of milestone 1 scope): {other}")
print(f"falsifying observations: {bad}")
