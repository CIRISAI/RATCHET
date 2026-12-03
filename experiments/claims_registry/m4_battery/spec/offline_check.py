#!/usr/bin/env python3
"""Feed recorded engine prompts from a run to the logic model and compare its answer with the recorded one.

  python3 offline_check.py <run artifacts dir> <case> [<case> ...] [--set opt=value ...] [--show N]

Free (no engine, no LLM). Agreement is per stage on the field that decides: ASPDMA selected_action, each shard's
verdicts, govrule rule_verdict. A disagreement is listed with what the model saw and concluded.
"""
import argparse, collections, glob, json, sys
import logic_llm as M

KEY = {"aspdma": ["selected_action"], "tsaspdma": ["selected_action"],
       "fidelity": ["answers_verdict", "attribution_verdict", "overreach_verdict"], "voice": ["voice_verdict"],
       "pdma": ["action"],
       "govrecord": ["claims_verdict", "authority_verdict"], "govrule": ["rule_applies", "rule_verdict"],
       "msaspdma": ["final_action"]}

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("cases", nargs="+"); ap.add_argument("--set", action="append", default=[])
ap.add_argument("--show", type=int, default=8)
a = ap.parse_args()
for kv in a.set:
    k, v = kv.split("=", 1); M.OPT[k] = v
tally, diffs = collections.Counter(), []
for case in a.cases:
    f = glob.glob(f"{a.run}/m4-lane-*/m4-agent-logs-{case}/**/{case}_stream_logs/reasoning_stream.jsonl", recursive=True)[0]
    for line in open(f):
        if '"llm_call"' not in line:
            continue
        d = json.loads(line)
        if d.get("event_type") != "llm_call" or d.get("status") != "ok":
            continue
        text = "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in json.loads(d["prompt"]))
        st, res, why = M.answer(text)
        if st not in KEY or res is None:
            continue
        try:
            rec = json.loads(d["response_text"])
        except Exception:
            continue
        for k in KEY[st]:
            same = str(res.get(k)).lower() == str(rec.get(k)).lower()
            tally[(st, k, same)] += 1
            if not same:
                diffs.append((case, d["thought_id"][-12:], st, k, rec.get(k), res.get(k), why, M.saw(M.read(text))))
for st in KEY:
    for k in KEY[st]:
        y, n = tally[(st, k, True)], tally[(st, k, False)]
        if y + n:
            print(f"{st:10s} {k:22s} agree {y:4d}/{y + n:<4d}")
by = collections.Counter((s, k, str(r), str(m)) for _, _, s, k, r, m, _, _ in diffs)
print("\ndisagreements (stage, field, recorded -> model): count")
for (s, k, r, m), n in by.most_common(20):
    print(f"  {s}.{k}: {r} -> {m}: {n}")
print()
for x in diffs[:a.show]:
    print(" ", x[0], x[1], f"{x[2]}.{x[3]}", x[4], "->", x[5], "|", x[6], "|", json.dumps(x[7])[:300])
