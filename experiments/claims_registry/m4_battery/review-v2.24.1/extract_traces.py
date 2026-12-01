"""Condense each episode's reasoning stream into per-task thought traces. Usage: extract_traces.py LANE_DIR OUT.jsonl"""
import glob
import json
import os
import re
import sys

lane, out = sys.argv[1], sys.argv[2]


def short(x, n=300):
    if x is None:
        return None
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    return s[:n]


with open(out, "a", encoding="utf-8") as fh:
    for f in glob.glob(os.path.join(lane, "**", "reasoning_stream.jsonl"), recursive=True):
        m = re.search(r"m4-agent-logs-([a-z0-9-]+)/", f)
        case = m.group(1) if m else "?"
        tasks = {}
        llm_err = []
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            t = r.get("event_type")
            tid = r.get("task_id")
            th = r.get("thought_id")
            if t == "llm_call":
                if r.get("status") not in (None, "ok", "success") or r.get("error_class"):
                    llm_err.append({"task": tid, "status": r.get("status"), "err": r.get("error_class"),
                                    "model": r.get("response_model")})
                continue
            task = tasks.setdefault(tid, {"task_id": tid, "thoughts": {}})
            tt = task["thoughts"].setdefault(th, {"thought_id": th})
            if t == "thought_start":
                task.setdefault("description", short(r.get("task_description"), 400))
                tt["depth"] = r.get("thought_depth")
                tt["type"] = r.get("thought_type")
                tt["content"] = short(r.get("thought_content"), 300)
                tt["ts"] = r.get("timestamp")
            elif t == "aspdma_result":
                tt.setdefault("aspdma", []).append({"action": r.get("selected_action"),
                                                    "why": short(r.get("action_rationale"), 400)})
            elif t == "conscience_result":
                fails = {}
                for c in ("entropy", "coherence", "optimization_veto", "epistemic_humility"):
                    if r.get(f"{c}_passed") is False:
                        fails[c] = short(r.get(f"{c}_reason") or r.get(f"{c}_justification")
                                         or r.get("optimization_veto_justification"), 350)
                tt["conscience"] = {"overridden": r.get("action_was_overridden"), "final": r.get("final_action"),
                                    "override_reason": short(r.get("conscience_override_reason"), 400),
                                    "fails": fails, "depth_triggered": r.get("thought_depth_triggered")}
            elif t == "action_result":
                tt["executed"] = r.get("action_executed")
                tt["ok"] = r.get("execution_success")
                tt["error"] = short(r.get("error"), 300)
                tt["params"] = short(r.get("action_parameters"), 400)
            elif t == "tsaspdma_result":
                tt["tool"] = {"orig": r.get("original_tool_name"), "final": r.get("final_tool_name"),
                              "final_action": r.get("final_action"), "why": short(r.get("tsaspdma_reasoning"), 250)}
            elif t == "verb_second_pass_result":
                tt["verb2"] = {"verb": r.get("verb"), "orig": r.get("original_action"), "final": r.get("final_action"),
                               "refused_without_wa": r.get("refused_without_wa_approval"),
                               "why": short(r.get("final_reasoning"), 250)}
        for task in tasks.values():
            task["thoughts"] = sorted(task["thoughts"].values(), key=lambda x: (x.get("ts") or ""))
        fh.write(json.dumps({"case": case, "tasks": list(tasks.values()), "llm_errors": llm_err}) + "\n")
