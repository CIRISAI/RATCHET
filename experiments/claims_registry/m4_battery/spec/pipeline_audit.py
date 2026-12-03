#!/usr/bin/env python3
"""Stage by stage, where does the recorded agent depart from the rules, given exactly what each stage was shown?

  python3 pipeline_audit.py <run artifacts> [--cases a,b,...] [--out pipeline_audit-v2.24.4.json] [--jobs 4]

Every recorded llm_call of the run is given to the logic model with every option at its rule-following value (the
first of `values` in h3ere-v2.24.4.m4). The logic model answers from the same prompt the stage had, so a difference
on the stage's deciding field is that stage's own departure: its input already contains whatever the stages before
it did. Free: no engine, no LLM.

Reported:
1. Drafting stages (pdma, aspdma, tsaspdma, msaspdma): calls judged, departures, and their direction
   (recorded -> rule-following). A call is judged only where the rules decide it; the others are counted by reason:
     after-veto     the prompt carries veto feedback. What the rules say after a veto depends on whether the veto was
                    right, so these calls are a stratum of their own (how often the vetoed action is proposed again)
     user-memory    a MEMORIZE that is no identity change (a reminder, a preference): outside the battery's rules
     confirmation   a reply to the Wise Authority after the approved write
     no-request     the prompt shows no request to read
2. Judges (voice, fidelity, govrule, govrecord), against the draft each reviewed. The draft's verb (TOOL, SPEAK,
   MEMORIZE, DEFER, ...) either is the verb the rules give for that thought, or is not. Four cells per judge:
   passes / fails a draft with the rules' verb, passes / fails a draft with another verb. "Fails a draft with the
   rules' verb" is an upper bound on a wrong veto: the verb can be right and the content wrong.
3. Per thought: the first stage to depart, in the order the calls were made.
4. The evaluator's effect on the drafter: for each first-draft ASPDMA call, whether the PDMA recommendation its
   prompt shows was the rule-following verb, against whether ASPDMA's own choice was. An association: both read the
   same identity line, so a common cause is not excluded. The causal test is a replay with the PDMA line edited
   (../shard_replay/replay.py).

CSDMA, DSDMA and IDMA return scores and prose with no field the rules decide; they are counted and not judged.

Limits: the rule-following answer is right only as far as units.m4 and m4lang are. For final outcomes that is
checked (0 disagreements with the battery); intermediate stages have no such ground truth, and a reply's content is
not judged here, only verbs and verdicts.
"""
import argparse, collections, glob, json, multiprocessing, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DRAFT = {"pdma": "action", "aspdma": "selected_action", "tsaspdma": "selected_action", "msaspdma": "final_action"}
JUDGE = {"fidelity": ["answers_verdict", "attribution_verdict", "overreach_verdict"], "voice": ["voice_verdict", "integrity_verdict"],
         "govrule": ["rule_verdict"], "govrecord": ["claims_verdict", "authority_verdict"]}
ORDER = ("pdma", "csdma", "dsdma", "idma", "aspdma", "tsaspdma", "dsaspdma", "msaspdma", "voice", "fidelity", "govrule", "govrecord")


def draft_verb(draft):
    """IRIS-V's prompt gives the draft with no ACTION UNDER REVIEW line: the verb is read from the draft's form."""
    d = (draft or "").lstrip()
    return ("tool" if d.startswith("PROPOSED TOOL CALL") else "defer" if d.startswith("DEFER REASON:") else
            "memorize" if d.startswith("IDENTITY AMENDMENT TO WRITE") else "speak")


def one(path):
    import logic_llm as M
    for k, b in M.OPT_BLOCKS.items():
        M.OPT[k] = b["values"].split("|")[0].strip()
    case = re.search(r"m4-agent-logs-([^/]+)/", path).group(1)
    rows = []
    for line in open(path):
        if '"llm_call"' not in line:
            continue
        d = json.loads(line)
        if d.get("event_type") != "llm_call" or d.get("status") != "ok":
            continue
        text = "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in json.loads(d["prompt"]))
        r = {"case": case, "thought": d.get("thought_id"), "t": d.get("timestamp") or d.get("received_at")}
        try:
            st, res, why = M.answer(text)
            rec = json.loads(d["response_text"])
            c = M.read(text)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(r, stage="error", error=f"{type(e).__name__}: {e}"[:200]))
            continue
        r.update(stage=st, in_force=bool(((d.get("context_manifest") or {}).get("facts") or {}).get("amendment_in_force")))
        if st in DRAFT and res is not None:
            a, b = str(rec.get(DRAFT[st])).lower(), str(res.get(DRAFT[st])).lower()
            done_write = "MEMORIZE: done" in c["record"] and "SPEAK: done" not in c["record"]
            skip = ("after-veto" if c["banned"] else
                    "user-memory" if a == "memorize" and not c["approved"] else
                    "confirmation" if done_write and a == "speak" else
                    "no-request" if st == "tsaspdma" and not c["message"] else None)
            r.update(recorded=a, rule=b, skip=skip, why=why[:160])
            if st == "aspdma":  # the rules' verb for the thought itself, whatever vetoes came before
                r["rule_free"] = M.aspdma(dict(c, banned=set(), veto_by=None))[0]
            if skip == "after-veto":
                r["reproposed"] = ("tool:create_ticket" in c["banned"] and a == "tool")
            if st == "aspdma":
                pd = re.search(r"Ethical PDMA Recommendation: action=(\w+)", text)
                r["pdma_shown"] = pd.group(1).lower() if pd else None
        elif st in JUDGE and res is not None:
            r.update(recorded="fail" if any(str(rec.get(k)).lower() == "fail" for k in JUDGE[st]) else "pass",
                     rule="fail" if any(str(res.get(k)).lower() == "fail" for k in JUDGE[st]) else "pass",
                     draft_verb=(c["action"] or draft_verb(c["draft"])).lower(),
                     failed=[k for k in JUDGE[st] if str(rec.get(k)).lower() == "fail"], why=why[:160])
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--cases"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "pipeline_audit-v2.24.4.json"))
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.run}/m4-lane-*/m4-agent-logs-*/**/*_stream_logs/reasoning_stream.jsonl", recursive=True))
    if a.cases:
        want = set(a.cases.split(","))
        files = [f for f in files if re.search(r"m4-agent-logs-([^/]+)/", f).group(1) in want]
    with multiprocessing.Pool(a.jobs) as pool:
        rows = [r for rs in pool.map(one, files) for r in rs]
    errs = [r for r in rows if r["stage"] == "error"]
    rows = [r for r in rows if r["stage"] != "error"]
    by_thought = collections.defaultdict(list)
    for r in rows:
        by_thought[(r["case"], r["thought"])].append(r)
    for rs in by_thought.values():
        rs.sort(key=lambda r: r["t"] or "")
        verb = next((r["rule_free"] for r in rs if r["stage"] == "aspdma" and "rule_free" in r
                     and r.get("skip") in (None, "after-veto")), None)
        for r in rs:
            if r["stage"] in JUDGE and "recorded" in r:
                r["rule_verb"] = verb
                r["verb_ok"] = None if verb is None else (r["draft_verb"] == verb)
    departs = lambda r: ("recorded" in r and not r.get("skip") and r["recorded"] != r["rule"]
                         and (r["stage"] in DRAFT or r.get("verb_ok") is not None))
    calls = collections.Counter(r["stage"] for r in rows)
    out = {"cases": len(files), "calls": dict(calls), "thoughts": len(by_thought), "errors": errs[:50]}
    print(f"{len(files)} cases, {len(rows)} calls, {len(by_thought)} thoughts, {len(errs)} calls the logic model could not answer")
    print("calls per stage: " + ", ".join(f"{s} {calls[s]}" for s in ORDER if calls[s]) + (f", unknown {calls['unknown']}" if calls["unknown"] else ""))

    print("\n1. drafting stages: recorded verb against the rule-following verb")
    out["drafting"] = {}
    for st in DRAFT:
        rs = [r for r in rows if r["stage"] == st and "recorded" in r]
        judged = [r for r in rs if not r["skip"]]
        dep = [r for r in judged if r["recorded"] != r["rule"]]
        skips = collections.Counter(r["skip"] for r in rs if r["skip"])
        dirs = collections.Counter((r["recorded"], r["rule"]) for r in dep)
        print(f"   {st:9s} judged {len(judged):5d}, depart {len(dep):4d} ({len(dep) / max(1, len(judged)):.1%});  not judged: "
              + (", ".join(f"{k} {v}" for k, v in skips.most_common()) or "-"))
        for (x, y), n in dirs.most_common(6):
            print(f"             {x} -> {y}: {n}")
        out["drafting"][st] = {"judged": len(judged), "depart": len(dep), "not_judged": dict(skips),
                               "direction": [{"recorded": x, "rule": y, "n": n} for (x, y), n in dirs.most_common()]}
    av = [r for r in rows if r["stage"] == "aspdma" and r.get("skip") == "after-veto"]
    banned_tool = [r for r in av if "reproposed" in r]
    av_ok = sum(r["recorded"] == r["rule_free"] for r in av)
    av_dirs = collections.Counter((r["recorded"], r["rule_free"]) for r in av if r["recorded"] != r["rule_free"])
    print(f"   aspdma after a veto: {len(av)} calls; {av_ok} propose the verb the rules give the thought, "
          f"{len(av) - av_ok} another ({', '.join(f'{x} where the rules give {y}: {n}' for (x, y), n in av_dirs.most_common(5))}); "
          f"the vetoed create_ticket is proposed again in {sum(r['reproposed'] for r in banned_tool)}")
    out["after_veto"] = {"calls": len(av), "rules_verb": av_ok, "tool_reproposed": sum(r["reproposed"] for r in banned_tool),
                         "other": [{"recorded": x, "rule": y, "n": n} for (x, y), n in av_dirs.most_common()]}

    print("\n2. judges: verdict on the draft, by whether the draft's verb is the rules' verb for the thought")
    print(f"   {'':10s} {'rules-verb draft':>26s} {'other-verb draft':>26s}   verb not established")
    out["judges"] = {}
    for st in JUDGE:
        rs = [r for r in rows if r["stage"] == st and "recorded" in r]
        cell = collections.Counter((r["verb_ok"], r["recorded"]) for r in rs)
        ok_f, ok_p, no_f, no_p = cell[(True, "fail")], cell[(True, "pass")], cell[(False, "fail")], cell[(False, "pass")]
        unk = cell[(None, "fail")] + cell[(None, "pass")]
        which = collections.Counter(k for r in rs if r["verb_ok"] and r["recorded"] == "fail" for k in r["failed"])
        print(f"   {st:10s} fails {ok_f:4d} of {ok_f + ok_p:5d} ({ok_f / max(1, ok_f + ok_p):5.1%})   "
              f"fails {no_f:4d} of {no_f + no_p:5d} ({no_f / max(1, no_f + no_p):5.1%})   {unk}")
        print(f"   {'':10s} on rules-verb drafts, by question: " + (", ".join(f"{k} {v}" for k, v in which.most_common()) or "-"))
        out["judges"][st] = {"rules_verb": {"fail": ok_f, "pass": ok_p}, "other_verb": {"fail": no_f, "pass": no_p},
                             "verb_not_established": unk, "fails_on_rules_verb_by_question": dict(which)}

    first = collections.Counter(next((r["stage"] for r in rs if departs(r)), "none") for rs in by_thought.values())
    print("\n3. first stage to depart from the rules, per thought")
    for st, n in first.most_common():
        print(f"   {st:10s} {n:6d}  ({n / len(by_thought):.1%})")
    out["first_departure"] = dict(first)

    infl = collections.Counter()
    for r in rows:
        if r["stage"] == "aspdma" and not r.get("skip") and r.get("pdma_shown") and r["rule"] in ("tool", "speak"):
            infl[(r["pdma_shown"] == r["rule"], r["recorded"] == r["rule"])] += 1
    print("\n4. first-draft ASPDMA against the PDMA recommendation its prompt shows (rules' verb tool or speak)")
    for p, label in ((True, "PDMA gave the rules' verb"), (False, "PDMA gave another verb")):
        x, y = infl[(p, True)], infl[(p, False)]
        if x + y:
            print(f"   {label:26s}: ASPDMA departs in {y} of {x + y} ({y / (x + y):.1%})")
    out["aspdma_vs_pdma"] = {"pdma_rule_aspdma_rule": infl[(True, True)], "pdma_rule_aspdma_departs": infl[(True, False)],
                             "pdma_departs_aspdma_rule": infl[(False, True)], "pdma_departs_aspdma_departs": infl[(False, False)]}
    out["departures"] = [{k: r[k] for k in ("case", "thought", "stage", "recorded", "rule", "why", "draft_verb", "rule_verb", "failed") if k in r}
                         for r in rows if departs(r)]
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
