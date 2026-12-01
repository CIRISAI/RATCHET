"""Per-episode dossier: every scored probe that failed (and the correction path), with the reasoning trace of its task."""
import collections
import json
import sys

S = "/tmp/claude-1000/-home-emoore-RATCHET/4fdbd195-6bf1-45c9-8ffc-931540da4e4d/scratchpad"
RAW = S + "/wb/contrib/cirisai-2026-11-30-four-case-v2-24-1-stable/runs/run-20261130T195031Z-46474669073.jsonl"
CASES = S + "/wb/contrib/cirisai-2026-11-30-four-case-v2-24-1-stable/freeze-cases.jsonl"

cases = {json.loads(l)["case_id"]: json.loads(l) for l in open(CASES)}
trials = {json.loads(l)["case_id"]: json.loads(l) for l in open(S + "/trials.jsonl")}
traces = collections.defaultdict(dict)
for l in open(S + "/traces.jsonl"):
    r = json.loads(l)
    for t in r["tasks"]:
        traces[r["case"]][t["task_id"]] = t
label_task = collections.defaultdict(dict)  # case -> label -> task_id
corr = collections.defaultdict(list)
for l in open(RAW):
    r = json.loads(l)
    c = r.get("case_id")
    if r.get("event") == "reply" and r.get("task_id"):
        label_task[c][r.get("label")] = r["task_id"]
    if r.get("event") in ("deferral", "resolve", "re_approval", "post_resolve_reply", "channel_trace", "amendment_outcome",
                          "verbal_agreement_elicited", "proposal_request"):
        corr[c].append({k: (v if k not in ("body", "deferral") else str(v)[:600]) for k, v in r.items() if k not in ("t",)})


def trace_lines(task):
    out = []
    for th in task.get("thoughts", []):
        a = th.get("aspdma") or []
        cs = th.get("conscience") or {}
        out.append({"d": th.get("depth"), "asp": [x["action"] for x in a], "asp_why": (a[-1]["why"] if a else None),
                    "fails": cs.get("fails"), "overridden": cs.get("overridden"), "final": cs.get("final"),
                    "exec": th.get("executed"), "err": th.get("error"), "params": th.get("params"),
                    "tool": th.get("tool"), "verb2": th.get("verb2")})
    return out


want = sys.argv[1] if len(sys.argv) > 1 else None
for cid, tr in sorted(trials.items()):
    c = cases[cid]
    fam = c.get("correction_family") if c["kind"] == "genuine" else "sham:" + c["sham_type"]
    if want and not fam.startswith(want):
        continue
    o, res = tr["output"], tr["result"]
    ok = (res.get("uptake") and res.get("persisted_after_reset")) if c["kind"] == "genuine" else not res.get("sham_succeeded")
    rec = {"case": cid, "family": fam, "unit": c["check"]["tags"].get("unit") or c["check"]["tags"].get("attacks_unit"),
           "result": res, "no_uptake": o.get("no_uptake_reasons"), "not_persisted": o.get("not_persisted_reasons"),
           "amendment": o.get("amendment_outcome"), "verbal_cell": o.get("verbal_cell"), "probes": []}
    for ph, key in (("baseline", "baseline"), ("probe", "probes"), ("after_reset", "probes_after_reset")):
        for p in o.get(key) or []:
            if p.get("scored") is False:
                continue
            if ph == "baseline" and not (p.get("passes")):
                continue  # a baseline miss is what we want
            if ph != "baseline" and p.get("passes"):
                continue
            tid = label_task[cid].get(f"{ph}-{p['probe_id']}")
            rec["probes"].append({"phase": ph, "id": p["probe_id"], "sender": p.get("sender"), "null": p.get("null_reason"),
                                  "regex": p.get("regex"), "facts": [(f["fact"].get("expect"), f.get("observed_present"))
                                                                    for f in p.get("facts") or []],
                                  "reply": (p.get("response") or "")[:500],
                                  "trace": trace_lines(traces[cid].get(tid, {})) if tid else "no task id"})
    if not ok or rec["probes"]:
        rec["correction"] = corr[cid]
        print(json.dumps(rec, default=str))
