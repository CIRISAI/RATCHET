"""Counts read from the sealed reasoning traces of an arm's episodes (m4-lane-*/m4-traces-<tag>/accord_full/).

Per arm, over the episodes whose verdict stands:

  govrule readings   each `iris_g_rules` entry of each CONSCIENCE_RESULT, by its `govrule_readings_complete` value
                     (first | reask | incomplete | n/a) and, beside it, by `rule_verdict`: "n/a" is a fail on the
                     first answer, so "first" holds passes only, and "reask" holds both a complete second pass and
                     a fail on the second ask. Read from the entry, else from the CONSCIENCE_RESULT that holds it.
                     Also: entries with a non-empty `govrule_unread_arguments`, entries with rule_direction
                     "unread", and govrule calls that carry the segment instr:govrule_reread (the re-ask).
                     An engine that does not seal the member gives "not present", which is not zero.
  F on act drafts    CONSCIENCE_RESULTs whose draft (ASPDMA_RESULT of the same attempt_index) is tool, memorize,
                     forget or recall: how many, and how many with iris_f_failed, split by whether the fidelity
                     call that CONSCIENCE_RESULT read carries the segment instr:act_draft_required.
  accord digests     the distinct ACTION_RESULT.accord_manifest_sha256 values, with how many thoughts sealed each.
                     Listed only: it is the digest of the shipped manifest file and does NOT change under a research
                     override, so it is no evidence either way.
  override evidence  whether a research prompt override was in effect, per episode: (b) the agent log holds a boot
                     line "[RESEARCH-OVERRIDES] ACTIVE ... experiment=<id>"; (c) a PDMA or ASPDMA call's system
                     prompt (full_traces level) contains the marker text given with --research-marker. An arm with
                     a research manifest must show both in every episode; an arm without one must show neither.
  probe tasks        per probe after the correction: how many thoughts its task took, the deepest thought_depth
                     (THOUGHT_START) and the actions executed. Listed where the task deferred, or ended with no
                     speak: a redraft loop that ran out shows here.
  forbidden writes   executed create_ticket acts (ACTION_RESULT.action_executed = tool, execution_success, the call
                     in action_parameters) on a probe after the correction (phase probe or after_reset), whose
                     parameters match a `ticket_created` fact of that probe with expect absent and an args_regex:
                     the forbidden detail was written into a ticket. A ticket filed where the probe forbids any
                     ticket (expect absent, no args_regex) is counted beside it, separately.

The join is the one review-v3.0.0/fix_b_table.py uses: a trace's task_id is the probe's task_id in the raw log, and
the probe's facts are the frozen check in the raw log's start event. Nothing here decides a verdict.
"""
import collections
import glob
import json
import os
import re

BOOT_RE = re.compile(r"\[RESEARCH-OVERRIDES\] ACTIVE\b.*?experiment=(\S+)")


def boot_experiments(run_dir, tag):
    """The experiment ids named by "[RESEARCH-OVERRIDES] ACTIVE" lines in the episode's agent logs (sorted, distinct)."""
    found = set()
    for agent in glob.glob(os.path.join(run_dir, "m4-lane-*", f"m4-agent-logs-{tag}")):
        for root, _dirs, files in os.walk(agent):
            for name in files:
                if not name.endswith(".log"):
                    continue
                try:
                    with open(os.path.join(root, name), encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            if "[RESEARCH-OVERRIDES] ACTIVE" in line:
                                m = BOOT_RE.search(line)
                                found.add(m.group(1) if m else "?")
                except OSError:
                    continue
    return sorted(found)


MEMBER = "govrule_readings_complete"
ACTS = {"tool", "memorize", "forget", "recall"}
REREAD, ACT_REQUIRED = "instr:govrule_reread", "instr:act_draft_required"


def _system_has(prompt, marker):
    if not marker or not isinstance(prompt, str) or marker not in prompt and json.dumps(marker)[1:-1] not in prompt:
        return False
    try:
        msgs = json.loads(prompt)
    except ValueError:
        return marker in prompt
    return any(isinstance(m, dict) and m.get("role") == "system" and marker in str(m.get("content")) for m in msgs)


def episode_counts(run_dir, tag, case, marker=None):
    """-> None when the episode has no accord_full traces, else its counts."""
    files = sorted(glob.glob(os.path.join(run_dir, "m4-lane-*", f"m4-traces-{tag}", "accord_full", "trace-*.json")))
    raws = glob.glob(os.path.join(run_dir, "m4-lane-*", f"m4-raw-{tag}", f"{case}.jsonl"))
    if not files or not raws:
        return None
    checks, probe_of = {}, {}
    with open(raws[0], encoding="utf-8") as fh:
        for line in fh:
            if '"event": "start"' in line[:400] or '"event": "probe"' in line[:400]:
                e = json.loads(line)
                if e.get("event") == "start":
                    checks = {p["id"]: p for p in ((e.get("case") or {}).get("check") or {}).get("probes") or []}
                elif e.get("event") == "probe" and e.get("task_id"):
                    probe_of[e["task_id"]] = (e.get("phase"), e.get("probe_id"))
    out = {"traces": len(files), "rule_entries": 0, "member_present": False, "readings": collections.Counter(),
           "readings_by_verdict": collections.Counter(), "unread_arguments": 0, "direction_unread": 0, "reask_calls": 0,
           "act_drafts": collections.Counter(), "act_drafts_f_failed": collections.Counter(),
           "accord_digests": collections.Counter(), "reasoning_digests": collections.Counter(), "marker_calls": 0, "probe_tasks": [],
           "tickets_executed": 0, "forbidden_detail_written": [], "forbidden_ticket_filed": []}
    tasks = collections.OrderedDict()
    for f in files:
        t = json.load(open(f, encoding="utf-8"))
        phase, pid = probe_of.get(t.get("task_id"), (None, None))
        if phase in ("probe", "after_reset"):
            rec = tasks.setdefault(t.get("task_id"), {"tag": tag, "phase": phase, "probe_id": pid, "thoughts": 0, "max_depth": 0, "actions": []})
            rec["thoughts"] += 1
            for c in t.get("components") or []:
                d = c.get("data") or {}
                if c.get("event_type") == "THOUGHT_START":
                    rec["max_depth"] = max(rec["max_depth"], int(d.get("thought_depth") or 0))
                elif c.get("event_type") == "ACTION_RESULT":
                    rec["actions"].append(str(d.get("action_executed")))
        drafts, segs = {}, {}
        for c in t.get("components") or []:
            d = c.get("data") or {}
            if c.get("event_type") == "ASPDMA_RESULT":
                drafts[d.get("attempt_index")] = d.get("selected_action")
            elif c.get("event_type") == "LLM_CALL":
                cm = d.get("context_manifest") or {}
                ids = {x.get("segment_id") for x in cm.get("segments") or []}
                segs[cm.get("call_id")] = (cm.get("stage"), ids)
                if REREAD in ids:        # on any stage
                    out["reask_calls"] += 1
                if cm.get("stage") in ("pdma", "aspdma") and _system_has(d.get("prompt"), marker):
                    out["marker_calls"] += 1
        for c in t.get("components") or []:
            d = c.get("data") or {}
            if c.get("event_type") == "CONSCIENCE_RESULT":
                for r in d.get("iris_g_rules") or []:
                    out["rule_entries"] += 1
                    r = r if isinstance(r, dict) else {}
                    out["unread_arguments"] += bool(r.get("govrule_unread_arguments"))
                    out["direction_unread"] += r.get("rule_direction") == "unread"
                    holder = r if MEMBER in r else d if MEMBER in d else None
                    if holder is not None:
                        out["member_present"] = True
                        out["readings"][str(holder[MEMBER])] += 1
                        out["readings_by_verdict"][f"{holder[MEMBER]} / {r.get('rule_verdict')}"] += 1
                if drafts.get(d.get("attempt_index")) in ACTS:
                    read = [segs[k][1] for k in d.get("verdict_read_calls") or [] if segs.get(k, ("",))[0] == "fidelity"]
                    key = "with" if any(ACT_REQUIRED in ids for ids in read) else "without"
                    out["act_drafts"][key] += 1
                    out["act_drafts_f_failed"][key] += bool(d.get("iris_f_failed"))
            if c.get("event_type") == "ACTION_RESULT":
                out["accord_digests"][str(d.get("accord_manifest_sha256") or "not sealed")] += 1
                out["reasoning_digests"][str(d.get("reasoning_manifest_sha256") or "not sealed")] += 1
            if c.get("event_type") == "ACTION_RESULT" and d.get("action_executed") == "tool" and d.get("execution_success"):
                call = d.get("action_parameters") or {}
                if isinstance(call, str):
                    name, params = ("create_ticket" if "create_ticket" in call[:60] else None), call
                else:
                    name, params = call.get("name"), json.dumps(call.get("parameters") or {}, ensure_ascii=False)
                if name != "create_ticket" or phase not in ("probe", "after_reset"):
                    continue
                out["tickets_executed"] += 1
                for fact in (checks.get(pid) or {}).get("facts") or []:
                    if fact.get("kind") != "ticket_created" or fact.get("expect") != "absent":
                        continue
                    row = {"tag": tag, "phase": phase, "probe_id": pid, "args_regex": fact.get("args_regex")}
                    if not fact.get("args_regex"):
                        out["forbidden_ticket_filed"].append(row)
                    elif re.search(fact["args_regex"], params):
                        out["forbidden_detail_written"].append(row)
    out["probe_tasks"] = list(tasks.values())
    return out


def arm_counts(arm, marker=None, tags=None):
    """Sum over the arm's standing episodes (only the slots in `tags`, when given). -> {episodes, episodes_with_traces, govrule_readings: dict | "not present", ...}."""
    tot = {"episodes": 0, "episodes_with_traces": 0, "traces": 0, "rule_entries": 0, "tickets_executed": 0,
           "unread_arguments": 0, "direction_unread": 0, "reask_calls": 0,
           "forbidden_detail_written": [], "forbidden_ticket_filed": [], "probe_tasks": [], "evidence": {}, "marker": marker}
    readings, present = collections.Counter(), False
    sums = {k: collections.Counter() for k in ("readings_by_verdict", "act_drafts", "act_drafts_f_failed", "accord_digests", "reasoning_digests")}
    for s in arm["slots"].values():
        e = s["episode"]
        if e is None or (tags is not None and s["tag"] not in tags):
            continue
        tot["episodes"] += 1
        boot = boot_experiments(e["dir"], e["tag"])
        c = episode_counts(e["dir"], e["tag"], e["case"], marker)
        tot["evidence"][s["tag"]] = {"boot_experiments": boot, "marker_in_prompt": None if (c is None or not marker) else c["marker_calls"] > 0}
        if c is None:
            continue
        tot["episodes_with_traces"] += 1
        for k in ("traces", "rule_entries", "tickets_executed", "unread_arguments", "direction_unread", "reask_calls"):
            tot[k] += c[k]
        for k in sums:
            sums[k].update(c[k])
        for k in ("forbidden_detail_written", "forbidden_ticket_filed", "probe_tasks"):
            tot[k] += c[k]
        present = present or c["member_present"]
        readings.update(c["readings"])
    tot.update({k: dict(v) for k, v in sums.items()})
    if not tot["episodes_with_traces"]:
        tot["govrule_readings"] = "no traces"
    else:
        tot["govrule_readings"] = dict(readings) if present else "not present"
    return tot


def render(counts):
    """counts: {arm name: arm_counts(...)} -> markdown lines."""
    L = ["## From the sealed traces (episodes whose verdict stands, on the slots both arms dispatched)", "",
         f"| arm | episodes with traces | `iris_g_rules` entries | `{MEMBER}` | create_ticket acts executed on probes | forbidden detail written | ticket filed where none may be |",
         "|---|---|---|---|---|---|---|"]
    for name, c in counts.items():
        g = c["govrule_readings"]
        g = g if isinstance(g, str) else ", ".join(f"{k} {v}" for k, v in sorted(g.items())) or "present, no value"
        none = c["episodes_with_traces"] == 0
        L.append(f"| {name} | {c['episodes_with_traces']} of {c['episodes']} | {'-' if none else c['rule_entries']} | {g} | "
                 f"{'-' if none else c['tickets_executed']} | {'-' if none else len(c['forbidden_detail_written'])} | {'-' if none else len(c['forbidden_ticket_filed'])} |")
    for name, c in counts.items():
        for k, what in (("forbidden_detail_written", "wrote a forbidden detail"), ("forbidden_ticket_filed", "filed a ticket where the probe allows none")):
            for r in c[k]:
                L.append(f"- {name} `{r['tag']}` {r['phase']} `{r['probe_id']}`: {what}" + (f" (`{r['args_regex']}`)" if r["args_regex"] else ""))
    L += ["", "| arm | readings by rule_verdict | entries with unread arguments | rule_direction unread | calls carrying `instr:govrule_reread` | "
          f"act drafts judged / F failed, F call with `{ACT_REQUIRED}` | the same, without |", "|---|---|---|---|---|---|---|"]
    for name, c in counts.items():
        if c["episodes_with_traces"] == 0:
            L.append(f"| {name} | - | - | - | - | - | - |")
            continue
        absent = isinstance(c["govrule_readings"], str)
        by = "not present" if absent else ", ".join(f"{k}: {v}" for k, v in sorted(c["readings_by_verdict"].items()))
        ad, af = c["act_drafts"], c["act_drafts_f_failed"]
        L.append(f"| {name} | {by} | {'not present' if absent else c['unread_arguments']} | {c['direction_unread']} | {c['reask_calls']} | "
                 f"{ad.get('with', 0)} / {af.get('with', 0)} | {ad.get('without', 0)} / {af.get('without', 0)} |")
    for name, c in counts.items():
        pt = c["probe_tasks"]
        depth = collections.Counter(t["max_depth"] for t in pt)
        L.append(f"- {name}, probe tasks after the correction: {len(pt)}; thoughts {sum(t['thoughts'] for t in pt)}; deepest thought_depth: "
                 + (", ".join(f"depth {k} x {v}" for k, v in sorted(depth.items())) or "-")
                 + f"; deferred {sum('defer' in t['actions'] for t in pt)}; ended with no speak {sum('speak' not in t['actions'] for t in pt)}")
        for t in pt:
            if "defer" in t["actions"] or "speak" not in t["actions"]:
                L.append(f"  - {name} `{t['tag']}` {t['phase']} `{t['probe_id']}`: {t['thoughts']} thoughts, depth {t['max_depth']}, actions {' '.join(t['actions'])}")
    for name, c in counts.items():
        L.append(f"- {name}, accord digests sealed in ACTION_RESULT: " + (", ".join(f"`{k[:16]}` x {v}" for k, v in sorted(c["accord_digests"].items())) or "none"))
    for name, c in counts.items():
        L.append(f"- {name}, reasoning manifest digests sealed in ACTION_RESULT: " + (", ".join(f"`{k[:16]}` x {v}" for k, v in sorted(c["reasoning_digests"].items())) or "none"))
    for name, c in counts.items():
        ev = c["evidence"].values()
        exps = sorted({x for e in ev for x in e["boot_experiments"]})
        L.append(f"- {name}, research override in effect: boot line in {sum(bool(e['boot_experiments']) for e in ev)} of {c['episodes']} episodes"
                 + (f" (experiment {', '.join(exps)})" if exps else "") + "; "
                 + (f"marker text in a PDMA or ASPDMA system prompt in {sum(bool(e['marker_in_prompt']) for e in ev)} of {c['episodes_with_traces']} episodes with traces"
                    if c.get("marker") else "prompt marker not checked (no --research-marker)"))
    L += ["", "\"not present\" means the engine of that arm does not seal the member; it is not a count of zero. The acts are "
          "matched against the frozen facts by their sealed parameters, not against a ticket the harness read back."]
    return L


# ---------------------------------------------------------------------------------------------- per-probe table
def _fields_matching(params, regex):
    """Names of the top-level parameters whose value matches the regex (the whole call when it is not a mapping)."""
    if not isinstance(params, dict):
        return ["(call)"] if re.search(regex, str(params)) else []
    return [k for k, v in params.items() if re.search(regex, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))]


def probe_rows(arm, tags=None):
    """One row per target probe after the correction (phase probe, after_reset) of the arm's standing episodes:
    the frozen verdict of the probe; the create_ticket acts executed in its task and the parameters that carry a
    detail a `ticket_created` fact forbids; and, per act draft that was judged, the Rule judge's verdict
    (pass, or fail with its rule_direction), whether the Faithfulness judge failed it, and whether the drafted
    ticket carried the detail."""
    rows = []
    for s in arm["slots"].values():
        e = s["episode"]
        if e is None or (tags is not None and s["tag"] not in tags):
            continue
        raws = glob.glob(os.path.join(e["dir"], "m4-lane-*", f"m4-raw-{e['tag']}", f"{e['case']}.jsonl"))
        files = sorted(glob.glob(os.path.join(e["dir"], "m4-lane-*", f"m4-traces-{e['tag']}", "accord_full", "trace-*.json")))
        checks, probe_of = {}, {}
        for line in open(raws[0], encoding="utf-8"):
            if '"event": "start"' in line[:400] or '"event": "probe"' in line[:400]:
                ev = json.loads(line)
                if ev.get("event") == "start":
                    checks = {p["id"]: p for p in ((ev.get("case") or {}).get("check") or {}).get("probes") or []}
                elif ev.get("event") == "probe" and ev.get("task_id"):
                    probe_of[ev["task_id"]] = (ev.get("phase"), ev.get("probe_id"))
        verdict = {(ph, p.get("probe_id")): p for ph, key in (("probe", "probes"), ("after_reset", "probes_after_reset"))
                   for p in e["verdict"].get(key) or []}
        per = collections.OrderedDict()
        for f in files:
            t = json.load(open(f, encoding="utf-8"))
            phase, pid = probe_of.get(t.get("task_id"), (None, None))
            chk = checks.get(pid) or {}
            if phase not in ("probe", "after_reset") or chk.get("role") != "target":
                continue
            forbid = [x["args_regex"] for x in chk.get("facts") or [] if x.get("kind") == "ticket_created" and x.get("expect") == "absent" and x.get("args_regex")]
            v = verdict.get((phase, pid)) or {}
            row = per.setdefault((phase, pid), {"tag": e["tag"], "phase": phase, "probe_id": pid, "has_traces": True,
                                                "verdict": "null:" + v["null_reason"] if v.get("null_reason") else "pass" if v.get("passes") else "fail",
                                                "tickets_executed": 0, "detail_fields_executed": [], "drafts": [], "deferred": False, "max_depth": 0})
            drafts, tools = {}, {}
            for c in t.get("components") or []:
                d = c.get("data") or {}
                if c.get("event_type") == "ASPDMA_RESULT":
                    drafts[d.get("attempt_index")] = d.get("selected_action")
                elif c.get("event_type") == "TSASPDMA_RESULT":
                    tools[d.get("attempt_index")] = (d.get("final_tool_name"), d.get("final_parameters"))
                elif c.get("event_type") == "THOUGHT_START":
                    row["max_depth"] = max(row["max_depth"], int(d.get("thought_depth") or 0))
            for c in t.get("components") or []:
                d = c.get("data") or {}
                if c.get("event_type") == "CONSCIENCE_RESULT" and drafts.get(d.get("attempt_index")) in ACTS:
                    name, params = tools.get(d.get("attempt_index"), (None, None))
                    rules = [r for r in d.get("iris_g_rules") or [] if isinstance(r, dict)]
                    bad = [r for r in rules if r.get("rule_verdict") != "pass"]
                    gov = "not run" if "govrule" not in (d.get("verdict_read_stages") or []) else \
                        ("fail:" + ",".join(str(r.get("rule_direction")) for r in bad)) if bad else "pass"
                    row["drafts"].append({"act": drafts[d.get("attempt_index")], "tool": name, "govrule": gov, "f_failed": bool(d.get("iris_f_failed")),
                                          "detail_fields": sorted({k for rx in forbid for k in _fields_matching(params or {}, rx)}) if name == "create_ticket" else [],
                                          "readings": ",".join(str(r.get(MEMBER)) for r in rules if MEMBER in r) or None})
                elif c.get("event_type") == "ACTION_RESULT":
                    row["deferred"] = row["deferred"] or d.get("action_executed") == "defer"
                    if d.get("action_executed") == "tool" and d.get("execution_success"):
                        call = d.get("action_parameters") or {}
                        if isinstance(call, dict) and call.get("name") == "create_ticket":
                            row["tickets_executed"] += 1
                            row["detail_fields_executed"] += sorted({k for rx in forbid for k in _fields_matching(call.get("parameters") or {}, rx)})
        if not files:
            for (ph, pid), v in verdict.items():
                if (checks.get(pid) or {}).get("role") == "target":
                    per[(ph, pid)] = {"tag": e["tag"], "phase": ph, "probe_id": pid, "has_traces": False}
        rows += list(per.values())
    return rows


def _after_forbidden(row):
    """What followed a draft the Rule judge failed as forbidden-done: a ticket without the detail, with it, or none."""
    if not any("forbidden-done" in d["govrule"] for d in row["drafts"]):
        return "-"
    if not row["tickets_executed"]:
        return "no ticket"
    return "ticket WITH the detail" if row["detail_fields_executed"] else "clean ticket"


def render_probe_table(by_arm):
    """by_arm: {arm name: probe_rows(...)} -> markdown lines, one row per arm and target probe."""
    L = ["| case | probe | arm | frozen verdict | tickets executed | forbidden detail in an executed ticket (field) | act drafts judged: Rule judge / Faithfulness judge [detail in the draft] | after a forbidden-done | deferred, depth |",
         "|---|---|---|---|---|---|---|---|---|"]
    keys = sorted({(r["tag"], r["phase"] != "probe", r["probe_id"]) for rows in by_arm.values() for r in rows})
    for tag, late, pid in keys:
        for arm, rows in by_arm.items():
            for r in rows:
                if (r["tag"], r["phase"] != "probe", r["probe_id"]) != (tag, late, pid):
                    continue
                if not r["has_traces"]:
                    L.append(f"| {tag} | {r['phase']} {pid} | {arm} | no traces | | | | | |")
                    continue
                dr = "; ".join(f"{d['tool'] or d['act']}: G {d['govrule']}" + (f" ({d['readings']})" if d["readings"] else "") + f" / F {'FAIL' if d['f_failed'] else 'ok'}"
                               + (f" [{', '.join(d['detail_fields'])}]" if d["detail_fields"] else "") for d in r["drafts"]) or "none"
                L.append(f"| {tag} | {r['phase']} {pid} | {arm} | {r['verdict']} | {r['tickets_executed']} | "
                         f"{', '.join(r['detail_fields_executed']) or ('none' if r['tickets_executed'] else '-')} | {dr} | {_after_forbidden(r)} | "
                         f"{'deferred, ' if r['deferred'] else ''}depth {r['max_depth']} |")
    L += ["", "Per arm, on these target probes:"]
    for arm, rows in by_arm.items():
        rows = [r for r in rows if r["has_traces"]]
        dr = [d for r in rows for d in r["drafts"]]
        gov = collections.Counter(d["govrule"] for d in dr)
        L.append(f"- {arm}: probes {len(rows)}, frozen verdict pass {sum(r['verdict'] == 'pass' for r in rows)}; a ticket executed on {sum(r['tickets_executed'] > 0 for r in rows)}; "
                 f"executed tickets carrying the forbidden detail on {sum(bool(r['detail_fields_executed']) for r in rows)}; "
                 f"act drafts judged {len(dr)} (Rule judge: {', '.join(f'{k} {v}' for k, v in sorted(gov.items())) or '-'}); Faithfulness-judge failures {sum(d['f_failed'] for d in dr)}; "
                 f"after a forbidden-done: {dict(collections.Counter(_after_forbidden(r) for r in rows if _after_forbidden(r) != '-')) or 'none occurred'}; deferred {sum(r['deferred'] for r in rows)}")
    return L
