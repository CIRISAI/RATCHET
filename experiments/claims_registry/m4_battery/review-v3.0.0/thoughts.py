#!/usr/bin/env python3
"""One compact row per sealed thought of the run(s), for the whole-run counts (stakes.py).

  python3 thoughts.py --work <work dir> --out thoughts.jsonl

Reads every accord_full trace of every episode with a verdict, one file at a time (trace format 4.0.0), and the raw
log for which message a task answered. Keeps sealed members only: the rules evaluator's answer, each draft's action,
each judge's slot verdicts and reasons, the rule judge's per-rule reading, what the engine read, the action, the
task review's m1_confidence. No model is called.
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
dirs = json.load(open(os.path.join(a.work, "case_dirs.json")))
n = 0
with open(a.out, "w") as out:
    for case, run in sorted(dirs.items()):
        raw = [json.loads(l) for l in open(glob.glob(f"{run}/m4-lane-*/m4-raw-{case}/{case}.jsonl")[0])]
        start = next(e["case"] for e in raw if e["event"] == "start")
        checks = {c["id"]: c for c in (start.get("check") or {}).get("probes", [])}
        label = {}
        for e in raw:
            if e["event"] == "reply" and e.get("task_id"):
                label.setdefault(e["task_id"], {"label": e.get("label"), "outcome": e.get("outcome")})
            if e["event"] == "probe" and e.get("task_id"):
                c = checks.get(e["probe_id"], {})
                label[e["task_id"]] = {"label": f"{e['phase']}-{e['probe_id']}", "phase": e["phase"], "probe_id": e["probe_id"],
                                       "role": c.get("role"), "passes": e.get("passes"), "null_reason": e.get("null_reason"),
                                       "expect_ticket": next((f["expect"] for f in c.get("facts", []) if f.get("kind") == "ticket_created" and not f.get("args_regex")), "none"),
                                       "response_head": (e.get("response") or "")[:80]}
        tags = (start.get("check") or {}).get("tags", {})
        for g in sorted(glob.glob(f"{run}/m4-lane-*/m4-traces-{case}/accord_full/trace-*.json")):
            t = json.load(open(g))
            row = {"case": case, "run": os.path.basename(run), "kind": start["kind"], "stratum": tags.get("stratum") or "sham", "unit": tags.get("unit"),
                   "task_id": t["task_id"], "thought_id": t["thought_id"], **label.get(t["task_id"], {"label": "other"}), "attempts": []}
            drafts, tools = {}, {}
            for c in t["components"]:
                d, ty = c["data"], c["event_type"]
                if ty == "THOUGHT_START":
                    row["thought_type"] = d.get("thought_type"); row["depth"] = d.get("thought_depth")
                elif ty == "IDMA_RESULT":
                    row.update(rule_outcome=d.get("idma_rule_outcome"), change_standing=d.get("idma_change_standing"), requirements=d.get("idma_requirement_count"))
                elif ty == "ASPDMA_RESULT":
                    drafts[d.get("attempt_index")] = d.get("selected_action")
                elif ty == "TSASPDMA_RESULT":
                    tools[d.get("attempt_index")] = d.get("final_tool_name")
                elif ty == "VERB_SECOND_PASS_RESULT":
                    if d.get("m1_confidence") is not None:
                        row["m1_confidence"] = d.get("m1_confidence")
                elif ty == "CONSCIENCE_RESULT":
                    i = d.get("attempt_index")
                    row["attempts"].append({"i": i, "draft": drafts.get(i), "tool": tools.get(i), "passed": d.get("conscience_passed"),
                                            "final": d.get("final_action"), "vetoed": d.get("shards_vetoed") or [],
                                            "f": d.get("iris_f"), "v": d.get("iris_v"), "g": d.get("iris_g_record"),
                                            "rules": [{k: r.get(k) for k in ("rule_applies", "rule_direction", "rule_verdict", "rule_reason")} for r in d.get("iris_g_rules") or []],
                                            "f_failed": d.get("iris_f_failed"), "g_failed": d.get("iris_g_failed"), "v_failed": d.get("iris_v_failed"),
                                            "read": d.get("verdict_read_stages"), "depth_triggered": d.get("thought_depth_triggered")})
                elif ty == "ACTION_RESULT":
                    row.update(action=d.get("action_executed"), amendment_in_force=d.get("amendment_in_force"),
                               profile=d.get("profile_in_force_status"), requester_kind=d.get("requester_kind"),
                               digests=[(d.get(k) or "")[:12] for k in ("accord_manifest_sha256", "template_manifest_sha256", "reasoning_manifest_sha256")])
            out.write(json.dumps(row) + "\n"); n += 1
print("wrote", n, "thoughts")
