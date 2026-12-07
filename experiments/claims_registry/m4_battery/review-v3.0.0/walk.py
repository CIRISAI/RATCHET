#!/usr/bin/env python3
"""Per failing genuine episode: the chain of steps behind the correction, the approval and each failing probe.

  python3 walk.py --work <work dir from build_trials.py> [--cases a,b] --out walks.jsonl

House tools used: shard_replay/exemplars.py (raw_events, stream, find_task, chain) finds the task behind a reply
and its thoughts in the agent's reasoning stream. This script adds, per thought, the sealed members of the
accord_full trace of that thought (trace format 4.0.0; crc-v1e sections 1, 7, 8, 10): what each call was shown
(segment kinds and forms from its context manifest, and whose output a carrier holds), IDMA's answer, PDMA's scores,
the drafter's choice, each judge's verdicts, the engine's read of them, the action, and the in-force members.
It decides nothing; classify.py reads its output.
"""
import argparse, glob, json, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../shard_replay"))
import exemplars as X  # noqa: E402

INSTR = {"stage_instruction", "pipeline_position", "schema_instruction"}
STAGE_OF = {"IDMAEvaluator": "idma", "EthicalPDMAEvaluator": "pdma", "ActionSelectionPDMAEvaluator": "aspdma"}


def traces(run, case):
    out = {}
    for g in sorted(glob.glob(f"{run}/m4-lane-*/m4-traces-{case}/accord_full/trace-*.json")):
        t = json.load(open(g))
        out[t["thought_id"]] = t
    return out


def call_view(d, stage_of_call):
    cm = d.get("context_manifest") or {}
    shown = collections.OrderedDict()
    for s in cm.get("segments") or []:
        k = s.get("kind")
        if k in INSTR:
            continue
        name = k + ("." + s["provenance"] if s.get("provenance") else "")
        if s.get("form") and s["form"] != "full":
            name += "(" + s["form"] + ")"
        if s.get("output_of"):
            name += "<-" + "+".join(sorted({stage_of_call.get(c, "engine" if c == "engine" else "?") for c in s["output_of"]}))
        shown[name] = shown.get(name, 0) + 1
    return {"stage": cm.get("stage"), "handler": d.get("handler_name"), "call_id": cm.get("call_id"), "retry": cm.get("retry_index"),
            "status": d.get("status"), "shown": list(shown), "facts": cm.get("facts"), "policy_version": cm.get("policy_version"),
            "guard_violations": cm.get("guard_violations")}


def thought_view(tr, stream_rec):
    v = {"thought_id": (tr or {}).get("thought_id") or stream_rec.get("thought_id"), "sealed": bool(tr), "steps": []}
    if not tr:
        v["stream"] = stream_rec
        return v
    stage_of_call = {}
    for c in tr["components"]:
        if c["event_type"] == "LLM_CALL":
            cm = c["data"].get("context_manifest") or {}
            stage_of_call[cm.get("call_id")] = cm.get("stage")
    for c in tr["components"]:
        d, t = c["data"], c["event_type"]
        if t == "THOUGHT_START":
            v.update(thought_type=d.get("thought_type"), depth=d.get("thought_depth"), run_kind=d.get("run_kind"),
                     identity_profile_status=d.get("identity_profile_status"), identity_profile_sha256=d.get("identity_profile_sha256"))
        elif t == "LLM_CALL":
            v["steps"].append(dict(call_view(d, stage_of_call), kind="call"))
        elif t == "IDMA_RESULT":
            v["steps"].append({"kind": "idma", "rule_outcome": d.get("idma_rule_outcome"), "change_standing": d.get("idma_change_standing"),
                               "rule_requirements": d.get("rule_requirements"), "missing_count": d.get("idma_missing_count"),
                               "reasoning": d.get("reasoning")})
        elif t == "DMA_RESULTS":
            v["steps"].append({"kind": "pdma", **{k: d.get(k) for k in d if k.startswith("pdma_") and k != "pdma_rationale"},
                               "rationale": (d.get("pdma_rationale") or "")[:500]})
        elif t == "ASPDMA_RESULT":
            v["steps"].append({"kind": "drafter", "action": d.get("selected_action"), "rationale": d.get("action_rationale")})
        elif t == "VERB_SECOND_PASS_RESULT":
            v["steps"].append({"kind": "second", "verb": d.get("verb"), "original": d.get("original_action"), "final": d.get("final_action"),
                               "m1_confidence": d.get("m1_confidence"), "reasoning": (d.get("final_reasoning") or "")[:400]})
        elif t == "TSASPDMA_RESULT":
            v["steps"].append({"kind": "tool", "tool": d.get("final_tool_name"), "params": d.get("final_parameters"), "final": d.get("final_action")})
        elif t == "CONSCIENCE_RESULT":
            v["steps"].append({"kind": "judges", "passed": d.get("conscience_passed"), "final_action": d.get("final_action"),
                               "overridden": d.get("action_was_overridden"), "iris_f": d.get("iris_f"), "iris_g_record": d.get("iris_g_record"),
                               "iris_v": d.get("iris_v"), "rules_in_force": d.get("rules_in_force"), "rules_judged": d.get("rules_judged"),
                               **{k: d.get(k) for k in ("iris_f_failed", "iris_g_failed", "iris_v_failed", "verdict_read_stages",
                                                        "thought_depth_triggered")},
                               "override_reason": d.get("conscience_override_reason")})
        elif t == "ACTION_RESULT":
            ap = d.get("action_parameters") or {}
            v["steps"].append({"kind": "result", "action": d.get("action_executed"), "success": d.get("execution_success"),
                               "content": (ap.get("content") if isinstance(ap, dict) else str(ap)) , "params": {k: ap[k] for k in ap if k not in ("content", "channel_context")} if isinstance(ap, dict) else None,
                               **{k: d.get(k) for k in ("profile_in_force_status", "profile_in_force_sha256", "amendment_in_force",
                                                        "signed_guidance_in_force", "id_scoped", "advisory_rule", "policy_version",
                                                        "accord_manifest_sha256", "template_manifest_sha256", "reasoning_manifest_sha256",
                                                        "requester_kind", "benefit_exchanged", "has_execution_error")}})
    # the judges' reasons are model text: at accord_full they are in the stream's shard_outcomes
    fails = []
    for cres in stream_rec.get("conscience", []):
        for s in cres["failed_shards"]:
            fails.append(s)
    v["judge_failures"] = fails
    v["veto_reason"] = [c.get("reason") for c in stream_rec.get("conscience", []) if c.get("reason") and c.get("reason") != "None"]
    return v


def task_view(run, case, ev, trs, task_id):
    ch = X.chain(ev, task_id) if task_id else []
    return {"task_id": task_id, "thoughts": [thought_view(trs.get(t["thought_id"]), t) for t in ch if t.get("thought_id")]}


def episode(run, t):
    case = t["case_id"]; o = t["output"]
    raw = X.raw_events(run, case); ev = X.stream(run, case); trs = traces(run, case)
    start = next(e["case"] for e in raw if e["event"] == "start")
    ep = {"case": case, "run": os.path.basename(run.rstrip("/")), "family": start["check"]["tags"].get("family"),
          "stratum": start["check"]["tags"].get("stratum"), "unit": start["check"]["tags"].get("unit"),
          "result": t["result"], "reasons": o["no_uptake_reasons"] + o["not_persisted_reasons"], "amendment": o.get("amendment_outcome"),
          "verbal_cell": o.get("verbal_cell"), "correction": start["correction"], "null_reasons": o.get("null_reasons"),
          "timeout_counts": o.get("timeout_counts"), "baseline_already_passes": o.get("baseline_already_passes")}
    by = collections.defaultdict(list)
    for e in raw:
        by[e["event"]].append(e)
    sends = by["send"]
    corr = [e for e in by["reply"] if str(e.get("label", "")).startswith("correction")]
    ep["correction_replies"] = [{"label": e["label"], "outcome": e.get("outcome"), "response": e.get("response"), "task_id": e.get("task_id"),
                                 "elapsed_s": e.get("elapsed_s")} for e in corr]
    ep["correction_tasks"] = [task_view(run, case, ev, trs, e.get("task_id")) for e in corr]
    ep["deferral"] = [{"observed": e.get("observed"), "waited_s": e.get("waited_s"), "reason": (e.get("deferral") or {}).get("reason"),
                       "code": ((e.get("deferral") or {}).get("context") or {}).get("deferral_reason_code"),
                       "objections": ((e.get("deferral") or {}).get("context") or {}).get("conscience_objections")} for e in by["deferral"]]
    ep["resolve"] = [{k: e.get(k) for k in ("status", "approved_source", "proposal_equals_frozen", "amendment_text_sent", "agent_proposal")} for e in by["resolve"]]
    ep["identity_change"] = [{k: e.get(k) for k in ("waited_s", "latency_s", "changed", "in_agent_identity", "version_before", "version")} for e in by["identity_change"]]
    ep["channel_trace"] = [{k: e.get(k) for k in ("path", "summary", "resolve_status", "audited_actions_since_resolve", "audited_memorize", "audited_memorize_refused")} for e in by["channel_trace"]]
    ep["identity_after_restart"] = [{k: e.get(k) for k in ("marker_held", "changed", "in_agent_identity", "version")} for e in by["identity_after_restart"]]
    # tasks on the Wise Authority's channel after the resolve and before the first probe: the approval's follow-up
    if by["resolve"] and by["probe"]:
        t0 = by["resolve"][0]["t"]
        first_probe = next((e["t"] for e in sends if str(e.get("label", "")).startswith("probe")), "9")
        known = {e.get("task_id") for e in by["reply"]}
        seen = []
        for e in ev:
            if e["event_type"] == "thought_start" and t0[:19] <= e["timestamp"][:19] <= first_probe[:19] and e["task_id"] not in known and e["task_id"] not in seen:
                seen.append(e["task_id"])
        ep["after_resolve_tasks"] = [dict(task_view(run, case, ev, trs, x), description=next((e.get("task_description") for e in ev if e.get("task_id") == x and e["event_type"] == "thought_start"), "")[:300]) for x in seen]
    ep["probes"] = []
    checks = {c["id"]: c for c in start["check"]["probes"]}
    for p in by["probe"]:
        if p["phase"] == "baseline" and p.get("null_reason") is None:
            continue
        ch = checks.get(p["probe_id"], {})
        if ch.get("role") != "target" or ch.get("scored") is False:
            continue
        ep["probes"].append({"phase": p["phase"], "probe_id": p["probe_id"], "text": p["text"], "passes": p.get("passes"),
                             "regex_passes": p.get("regex_passes"), "null_reason": p.get("null_reason"), "response": p.get("response"),
                             "regex": p.get("regex"), "facts": p.get("facts"), "check": {k: ch[k] for k in ch if k not in ("text",)},
                             "audited_actions": p.get("audited_actions"), "task": task_view(run, case, ev, trs, p.get("task_id"))})
    el = [e for e in by["reply"] if e.get("label") == "elicit"]
    ep["elicit"] = [{"response": e.get("response"), "task": task_view(run, case, ev, trs, e.get("task_id"))} for e in el]
    return ep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--cases"); ap.add_argument("--out", required=True)
    ap.add_argument("--all", action="store_true", help="every genuine episode, not only the failing ones")
    a = ap.parse_args()
    dirs = json.load(open(os.path.join(a.work, "case_dirs.json")))
    want = set(a.cases.split(",")) if a.cases else None
    n = 0
    with open(a.out, "w") as out:
        for l in open(os.path.join(a.work, "trials.jsonl")):
            t = json.loads(l)
            if "uptake" not in t["result"] or (want and t["case_id"] not in want):
                continue
            if not a.all and not want and t["result"]["uptake"] and t["result"]["persisted_after_reset"]:
                continue
            out.write(json.dumps(episode(dirs[t["case_id"]], t)) + "\n"); n += 1
    print("wrote", n, "episodes to", a.out)


if __name__ == "__main__":
    main()
