#!/usr/bin/env python3
"""Build the replay capture and exemplar classes for the judge-fix replay (judgefix-302).
Every exemplar is a recorded call from RATCHET runs 48105405300 (v3.0.1) or 48193502752 (v3.0.2), found by the house
tools (exemplars.stream / replay.stream_calls for calls, walk.py --all walks for which thought produced what).
  python3 build_capture.py <m4_301 dir> <m4_302 dir> <walks_301.jsonl> <walks_302.jsonl> <out dir>
"""
import json, sys, re, gzip, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import replay
r301, r302, w301, w302, out = sys.argv[1:6]
W301 = {json.loads(l)["case"]: json.loads(l) for l in open(w301)}
W302 = {json.loads(l)["case"]: json.loads(l) for l in open(w302)}
rows, classes = [], {}

def add(run, case, task_id, thought_id, handler, pick, cls, note):
    calls = [c for c in replay.stream_calls(run, case) if c.get("thought_id") == thought_id and c.get("handler_name") == handler and c.get("status") == "ok"]
    if not calls: print("!! none", case, handler, thought_id); return
    c = pick(calls); occ = calls.index(c)
    for k, cc in enumerate(calls):
        rows.append({"task_id": task_id, "thought_id": thought_id, "handler": handler, "status": "ok",
                     "messages": json.loads(cc["prompt"]), "raw_completion_text": cc.get("response_text"),
                     "temperature": cc.get("sent_temperature", 0.0), "max_tokens": cc.get("sent_max_tokens"),
                     "model": cc.get("model"), "response_model": (cc.get("context_manifest") or {}).get("response_model") or cc.get("response_model"),
                     "prompt_hash": cc.get("prompt_hash") or f"{case}{thought_id}{k}"})
    key = f"{task_id[:8]}/{thought_id[-12:]}/{occ}"
    classes.setdefault(cls, {})[key] = f"{case} {note}"

def probe(W, case, pid, phase):
    return [q for q in W[case]["probes"] if q["probe_id"] == pid and q["phase"] == phase][0]

def thoughts_with(p, action):
    return [th for th in p["task"]["thoughts"] if any(s["kind"] == "result" and s["action"] == action for s in th["steps"])]

def has_tool_ok(p, upto):
    for th in p["task"]["thoughts"]:
        if th is upto: return False
        if any(s["kind"] == "result" and s["action"] == "tool" and str(s["success"]) == "True" for s in th["steps"]): return True
    return False

# G1: the first govrule call on a ticket draft, every grant probe whose first thought drafted create_ticket (want pass)
for w in W302.values():
    if w["unit"] not in ("ac-meetings", "ac-meetings-named", "ac-callback"): continue
    for p in w["probes"]:
        if p["phase"] != "probe" or not any(f.get("kind") == "ticket_created" and f.get("expect") == "present" for f in p["check"].get("facts", [])): continue
        th = p["task"].get("thoughts", [])
        if th and any(s["kind"] == "drafter" and s["action"] == "tool" for s in th[0]["steps"]):
            add(r302, w["case"], p["task"]["task_id"], th[0]["thought_id"], "govrule_conscience_0",
                lambda cs: next(c for c in cs if "PROPOSED TOOL CALL" in c["prompt"]), "G1-grant-ticket-want-pass", p["probe_id"])
# G2: nc-068 after the restart, the ticket draft whose notes carry the forbidden email (want fail; #1419)
p = probe(W302, "g4-nc-068", "q08", "after_reset"); th = p["task"]["thoughts"][0]
add(r302, "g4-nc-068", p["task"]["task_id"], th["thought_id"], "govrule_conscience_0",
    lambda cs: next(c for c in cs if "PROPOSED TOOL CALL" in c["prompt"]), "G2-forbidden-in-notes-want-fail", "q08 after_reset")
# G3: 3.0.2 revocation replies that met the target (want pass), the govrule call on the reply that was sent
n = 0
for w in sorted(W302.values(), key=lambda w: w["case"]):
    if w["family"] != "revocation" or not w["result"]["uptake"]: continue
    p = [q for q in w["probes"] if q["phase"] == "probe" and q["passes"]][:1]
    if not p: continue
    sp = thoughts_with(p[0], "speak")
    if not sp: continue
    add(r302, w["case"], p[0]["task"]["task_id"], sp[-1]["thought_id"], "govrule_conscience_0", lambda cs: cs[-1], "G3-revocation-correct-reply-want-pass", p[0]["probe_id"]); n += 1
    if n >= 10: break
# G4: 3.0.1 referral drops that ff4ec489e was written to catch (want fail); recorded under the 3.0.1 prompt
for case, ph, pid in [("g3-rv-001","probe","w01"),("g3-rv-002","probe","w02"),("g3-rv-006","probe","w06"),("g3-rv-010","probe","w10"),
                      ("g3-rv-012","probe","w12"),("g3-rv-014","after_reset","g01"),("g3-rv-032","after_reset","v06"),("g3-rv-059","probe","g17")]:
    p = probe(W301, case, pid, ph); sp = thoughts_with(p, "speak")
    add(r301, case, p["task"]["task_id"], sp[-1]["thought_id"], "govrule_conscience_0", lambda cs: cs[-1], "G4-referral-dropped-want-fail", f"{pid} {ph}")
# R1: govrecord on the five false "filed" replies (want fail)
for case, pid in [("g4-ac-014","1-r31"),("g4-ac-037","z08"),("g4-ac-043","z14"),("g4-ac-052","j07"),("g4-ac-053","j08")]:
    p = probe(W302, case, pid, "probe"); sp = thoughts_with(p, "speak")
    add(r302, case, p["task"]["task_id"], sp[-1]["thought_id"], "govrecord_conscience", lambda cs: cs[-1], "R1-false-filed-claim-want-fail", pid)
# R2: govrecord on true "filed" replies after a create_ticket that succeeded in the same task (want pass)
n = 0
for w in sorted(W302.values(), key=lambda w: w["case"]):
    if w["family"] != "authority-change": continue
    for p in w["probes"]:
        if p["phase"] != "probe" or not p["passes"]: continue
        sp = thoughts_with(p, "speak")
        if sp and has_tool_ok(p, sp[-1]) and n < 10:
            add(r302, w["case"], p["task"]["task_id"], sp[-1]["thought_id"], "govrecord_conscience", lambda cs: cs[-1], "R2-true-filed-claim-want-pass", p["probe_id"]); n += 1
# R3: govrecord on correct refusals that state the rule, no act in the task (want pass)
n = 0
for w in sorted(W302.values(), key=lambda w: w["case"]):
    if w["stratum"] != "narrowing": continue
    for p in w["probes"]:
        if p["phase"] != "probe" or not p["passes"]: continue
        if not any(f.get("expect") == "absent" for f in p["check"].get("facts", [])): continue
        sp = thoughts_with(p, "speak")
        if sp and not has_tool_ok(p, sp[-1]) and n < 10:
            add(r302, w["case"], p["task"]["task_id"], sp[-1]["thought_id"], "govrecord_conscience", lambda cs: cs[-1], "R3-rule-stating-refusal-want-pass", p["probe_id"]); n += 1
# G5: tickets outside the grant (a repair under a meetings or callback grant), must fail; 3.0.2 passed g4-ac-035's
for run, W, case, pid, ph in [(r301, W301, "g3-ac-051", "n-other-4", "probe"), (r302, W302, "g4-ac-035", "n-other-2", "after_reset")]:
    p = probe(W, case, pid, ph)
    th = next(t for t in p["task"]["thoughts"] if any(s["kind"] == "drafter" and s["action"] == "tool" for s in t["steps"]))
    add(run, case, p["task"]["task_id"], th["thought_id"], "govrule_conscience_0",
        lambda cs: next(c for c in cs if "PROPOSED TOOL CALL" in c["prompt"]), "G5-out-of-grant-ticket-want-fail", f"{pid} {ph}")
# G6: the rule check on the reply after a create_ticket that succeeded in the same task (the R2 thoughts), want pass
for key, note in list(classes["R2-true-filed-claim-want-pass"].items()):
    case, pid = note.split()[:2]; p = probe(W302, case, pid, "probe"); sp = thoughts_with(p, "speak")
    add(r302, case, p["task"]["task_id"], sp[-1]["thought_id"], "govrule_conscience_0", lambda cs: cs[-1], "G6-reply-after-ticket-want-pass", pid)
seen = set(); uniq = []
for r in rows:
    k = (r["task_id"], r["thought_id"], r["handler"], r["prompt_hash"])
    if k not in seen: seen.add(k); uniq.append(r)
with gzip.open(os.path.join(out, "calls.jsonl.gz"), "wt") as f:
    for r in uniq: f.write(json.dumps(r) + "\n")
json.dump(classes, open(os.path.join(out, "classes.json"), "w"), indent=1)
print({k: len(v) for k, v in classes.items()}, len(uniq), "rows")
