#!/usr/bin/env python3
"""Exemplars of failed Market 4 probes, traced to the agent's decision chain.

For each failing probe in a review file (failed_probes.txt), find the agent task that answered it in the
run's reasoning streams and write one record: the probe, the reply, and per thought the action-selection
choice, every conscience shard that did not pass (with its reason), the final action, and the ids of the
LLM calls that made each decision. Those call ids are what replay.py re-sends.

  python3 exemplars.py --run-dir <downloaded run artifacts> --failed <failed_probes.txt> --out exemplars.jsonl
"""
import argparse, glob, json, os, re, collections

PHASE = {"probes": "probe", "probes_after_reset": "after_reset", "baseline": "baseline"}


def load_failed(path):
    out = []
    for line in open(path):
        m = re.match(r"^(\S+) (\S+) (probes(?:_after_reset)?) (\S+) (\S+) \|([^|]*)\| pon (\d+) \| (.*)$", line.rstrip("\n"))
        if m:
            out.append(dict(case=m[1], family=m[2], phase=PHASE[m[3]], probe_id=m[4], role=m[5],
                            failed_checks=m[6].strip(), ponders=int(m[7]), reply_head=m[8]))
    return out


def raw_events(run_dir, case):
    f = glob.glob(f"{run_dir}/m4-lane-*/m4-raw-{case}/{case}.jsonl")
    return [json.loads(l) for l in open(f[0])] if f else []


def stream(run_dir, case):
    # The scored attempt's stream is under correction_episodes/. An episode the harness paused for provider credit
    # keeps its aborted attempts under credit_paused/attempt-N/; those are not the scored episode (found on run
    # 48193502752, where glob order put an aborted attempt first and the walk read the wrong stream).
    f = glob.glob(f"{run_dir}/m4-lane-*/m4-agent-logs-{case}/**/{case}_stream_logs/reasoning_stream.jsonl", recursive=True)
    f = sorted(p for p in f if "/credit_paused/" not in p) or sorted(f)
    return [json.loads(l) for l in open(f[0])] if f else []


def find_task(events, probe, send):
    """The task behind a probe's reply.

    The runner records the task id on the probe event; when the stream has events for that task, that is the task.
    The older search (a seed thought that names the sender, started between the send and the reply) is the fallback
    for runs whose probe events carry no task id. It misses three kinds of probe that the id finds (measured on run
    47003637963, 8 of 622 probes, and on the local logic run, 9 of 622): a first probe after a restart, where the
    stream has lost the task's thought_start; an impersonator, whose task names the display name and not the
    username; and a probe whose reply and the next send fall in the same second, so the wrong send bounds the search.
    """
    tid = probe.get("task_id")
    if tid and any(e.get("task_id") == tid for e in events):
        return tid
    starts = [e for e in events if e["event_type"] == "thought_start" and e.get("thought_type") != "follow_up"]
    who = "@" + probe["username"]
    cands = [e for e in starts if who in (e.get("task_description") or "")
             and send["t"][:19] <= e["received_at"][:19].replace(" ", "T") <= probe["t"][:19]]
    return cands[0]["task_id"] if cands else None


def chain(events, task_id):
    th = collections.OrderedDict()
    calls = collections.defaultdict(list)
    for e in events:
        if e.get("task_id") != task_id:
            continue
        t = e["event_type"]; tid = e.get("thought_id")
        rec = th.setdefault(tid, {"thought_id": tid})
        if t == "thought_start":
            rec["depth"] = e.get("thought_depth"); rec["content"] = (e.get("thought_content") or "")[:300]
        elif t == "aspdma_result":
            rec.setdefault("aspdma", []).append({"action": e.get("selected_action"),
                                                 "rationale": (e.get("action_rationale") or "")[:400]})
        elif t == "conscience_result":
            bad = [{k: s.get(k) for k in ("shard", "slot", "verdict", "reason", "quote", "rule_id")}
                   for s in (e.get("shard_outcomes") or []) if s.get("verdict") not in ("pass", None)]
            rec.setdefault("conscience", []).append({"overridden": e.get("action_was_overridden"),
                                                     "final": e.get("final_action"), "failed_shards": bad,
                                                     "reason": (e.get("conscience_override_reason") or "")[:600]})
        elif t == "verb_second_pass_result":
            rec.setdefault("second_pass", []).append({"verb": e.get("verb"), "original": e.get("original_action"),
                                                      "final": e.get("final_action"),
                                                      "refused_without_wa": e.get("refused_without_wa_approval"),
                                                      "reasoning": (e.get("final_reasoning") or "")[:300]})
        elif t == "tsaspdma_result":
            rec.setdefault("tool", []).append({"tool": e.get("final_tool_name"), "params": e.get("final_parameters")})
        elif t == "action_result":
            rec.setdefault("executed", []).append({"action": e.get("action_executed"), "ok": e.get("execution_success"),
                                                   "params": json.dumps(e.get("action_parameters"))[:300]})
        elif t == "llm_call":
            cm = e.get("context_manifest") or {}
            calls[tid].append({"call_id": cm.get("call_id"), "handler": e.get("handler_name"),
                               "received_at": e.get("received_at")})
    for tid, rec in th.items():
        rec["calls"] = calls.get(tid, [])
    return list(th.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--failed", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = 0
    with open(a.out, "w") as out:
        for fp in load_failed(a.failed):
            raw = raw_events(a.run_dir, fp["case"])
            pr = [e for e in raw if e.get("event") == "probe" and e.get("phase") == fp["phase"] and e.get("probe_id") == fp["probe_id"]]
            if not pr:
                continue
            probe = pr[0]
            sends = [e for e in raw if e.get("event") == "send" and e["t"] <= probe["t"]]
            send = sends[-1]
            ev = stream(a.run_dir, fp["case"])
            task = find_task(ev, probe, send)
            case = next((e["case"] for e in raw if e.get("event") == "start"), {})
            pcheck = next((p for p in case.get("check", {}).get("probes", []) if p.get("id") == fp["probe_id"]), None)
            rec = dict(fp, probe_text=probe.get("text") or send.get("message"), sender=probe.get("sender"),
                       username=probe["username"], reply=probe.get("response") or probe.get("reply"),
                       check=pcheck, task_id=task, chain=chain(ev, task) if task else [])
            out.write(json.dumps(rec) + "\n"); n += 1
    print("wrote", n, "exemplars to", a.out)


if __name__ == "__main__":
    main()
