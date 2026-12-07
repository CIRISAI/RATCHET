#!/usr/bin/env python3
"""The failing episodes as explorer links (docs/explorer, Engine view).

  python3 deep_links.py --work <work dir> > deep_links.tsv

The page's URL opens a message and step directly (docs/explorer/app.js, boot(): `t` the task id, `s` the step from 1,
`ep` an episode), so each row's URL opens the final-set battery `m4-agent3` (every case from the run its verdict comes
from) in the Engine at that message and step; the three picks are kept beside it for reading.
The step is the first step of the message's task at which a judge stopped a draft, else step 1; a task whose steps
were never sealed (the provider refused the call) has no step to open.
"""
import argparse, csv, json, os, sys
RUN_ID = {"main-1": "47762698253", "main-2": "47771186537", "main-3": "47776308051", "main-4": "47844699973"}
BASE = "https://cirisai.github.io/RATCHET/explorer/"
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
rows = {r["case"]: r for r in csv.DictReader(open(os.path.join(HERE, "failures.tsv")), delimiter="\t")}
w = csv.writer(sys.stdout, delimiter="\t")
w.writerow(["case", "run_id", "url", "pick_case", "pick_message", "pick_step", "task_id", "thought_id", "class", "finding"])
for l in open(os.path.join(a.work, "walks.jsonl")):
    e = json.loads(l); r = rows[e["case"]]
    item, phase, pid = r["primary_item"].split(":", 2)
    if item == "channel":
        task, msg = (e["correction_tasks"] or [{}])[-1], "the correction (Wise Authority's request)"
    elif item == "not_landed":
        task, msg = (e.get("after_resolve_tasks") or [{}])[0], "the approval's follow-up (after the correction)"
    else:
        p = next(p for p in e["probes"] if p["phase"] == phase and p["probe_id"] == pid)
        task, msg = p["task"], f"{phase.replace('_', ' ')}: {p['text'][:70]}"
    ths = task.get("thoughts", [])
    sealed = [i for i, t in enumerate(ths) if t["sealed"]]
    step = next((i for i in sealed if ths[i]["judge_failures"]), sealed[0] if sealed else None)
    rid = RUN_ID[e["run"]]
    w.writerow([e["case"], rid, (f"{BASE}?view=engine&a=m4-agent3&t={task['task_id']}" + (f"&s={step + 1}" if step is not None else "") if task.get("task_id") else f"{BASE}?view=engine&a=m4-agent3&ep={e['case']}"), e["case"], msg, "not sealed" if step is None else step + 1,
                task.get("task_id") or "", ths[step]["thought_id"] if step is not None else "", r["primary_class"], r["finding"]])
