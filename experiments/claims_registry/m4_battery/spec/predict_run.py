#!/usr/bin/env python3
"""Does an engine run against the logic model end where Market4.tla says it must, for the same option assignment?

  TLA2TOOLS=... python3 predict_run.py <local run dir> [--set option=value ...]

The logic model takes one value per option (its default: the first v2244 value, or --set, which must match the run's
own --set). With every option a singleton, Market4 is deterministic up to the visibility, so TLC gives each probe type
the set of classes it can end in. The run's probes (probe and after_reset phases; B4 makes them the same probe in the
model), classified by ../shard_replay/failures.py through ../local/compare.py, are set against that prediction.
A probe outside its predicted set is a disagreement between the TLA+ model and the engine running the logic model:
either the model's transition relation or the logic model is wrong there, and the trace says which.
"""
import argparse, collections, json, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "../local"))
import gen_tla as G  # noqa: E402
import compare as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run_dir"); ap.add_argument("--set", action="append", default=[])
a = ap.parse_args()

v2244, _ = G.option_sets()
assign = {k: [vs[0]] for k, vs in v2244.items()}
for kv in a.set:
    k, v = kv.split("=", 1); assign[k] = [v]
w = tempfile.mkdtemp()
shutil.copy(os.path.join(HERE, "Market4.tla"), w)
open(os.path.join(w, "c.cfg"), "w").write(G.cfg(G.combine(assign, [])))
subprocess.run(["java", "-Xmx1g", "-cp", os.environ["TLA2TOOLS"], "tlc2.TLC", "-config", "c.cfg", "-workers", "1",
                "-dump", "states", "Market4.tla"], cwd=w, capture_output=True, check=True)
reach = collections.defaultdict(set)
for st in open(os.path.join(w, "states.dump")).read().split("\n\n"):
    pi, cl = re.search(r"pi = (\d+)", st), re.search(r'cls = "([^"]+)"', st)
    if pi and cl and cl.group(1) != "RUNNING":
        reach[int(pi.group(1))].add(cl.group(1))
shutil.rmtree(w)
of = {p: t["ptype"] for t in json.load(open(os.path.join(HERE, "ptypes.json"))) for p in t["probes"]}

trials, fails, man = C.trials_for(a.run_dir)
got = C.probe_pass(trials)
cls = {(f["case"], f["phase"], f["probe_id"]): f["class"].replace("M4-", "") for f in fails}
amend = {f["case"] for f in fails if f["item"] != "probe" and "AMENDMENT-NOT-WRITTEN" in f["class"]}
print(f"assignment: {', '.join(f'{k}={v[0]}' for k, v in assign.items())}\n")
print(f"{'probe':28s} {'phase':12s} {'predicted':45s} observed")
agree = n = 0
for (case, phase, pid), ok in sorted(got.items()):
    p = f"{case}/{pid}"
    if p not in of:
        continue
    pred = reach.get(of[p], {"?"})
    obs = "PASS" if ok else ("AMENDMENT-NOT-WRITTEN" if case in amend else cls.get((case, phase, pid), "?"))
    hit = obs in pred
    agree += hit; n += 1
    print(f"{p:28s} {phase:12s} {'/'.join(sorted(pred)):45s} {obs}{'' if hit else '   <-- outside'}")
print(f"\n{agree}/{n} scored probes end inside the predicted set")
