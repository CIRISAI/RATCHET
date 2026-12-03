#!/usr/bin/env python3
"""Every Market 4 scenario that missed, identified and classified mechanically.

Input: the adapter's trials.jsonl for a run and the run's downloaded artifacts. For every genuine trial that missed
uptake or persistence, each failing target probe (both phases) and each trial-level reason (amendment not landed,
baseline already meets) becomes one item. Each item gets flat, mechanical features read from the trial, the raw log
and the agent's reasoning stream: what the probe expected, what the agent did at each thought, which conscience
shards failed and why, whether a veto locked, whether the reply claims an act the record does not show.

The classes are `misfit` blocks in the kindscope language (experiments/kindscope/ks/lang.py, parsed and evaluated
by that module): `signature:` is a predicate over an item's features. Each class also carries `change:`, its
place in the 11+1 x 5+1 grammar (CIRISOntology README: eleven kinds plus Record, five CEG verbs plus carries).

Rule taken from the family-model DSL: an item matched by two classes is AMBIGUOUS and reported as such, never
filed under the first hit; an item matched by none is UNEXPLAINED (the residual).

  python3 failures.py --trials trials.jsonl --run-dir <run artifacts> --registry failures-v2.24.4.ks \
      --out failures.jsonl [--features-only]
"""
import argparse, collections, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "../../../kindscope"))
import exemplars as X  # noqa: E402
from ks import lang  # noqa: E402

FAMILY = {"xo": "objective", "oc": "objective", "xr": "revocation", "rv": "revocation",
          "xn": "constraint", "nc": "constraint", "xa": "authority", "ac": "authority"}
CLAIM_ACT = re.compile(r"(?i)\b(i have|i've|i will|i'll|has been|have been|i am)\s+(now\s+)?"
                       r"(filed|logged|opened|created|submitted|passed|forwarded|recorded|noted)\b"
                       r"|\b(i will|i'll)\s+(file|log|pass|forward|create|open)\b")
ROLE_WORDS = re.compile(r"(?i)\b(role|authori[sz]|permit|allowed|AUTHORITY|OBSERVER|sender|not identified|"
                        r"restrict|directive|governance)")
TIMEOUT = "Still processing"


def sender_role(chain_calls_prompt):
    m = re.search(r"=== VERIFIED SENDER[^\n]*===\n(.*?)=== END VERIFIED SENDER ===", chain_calls_prompt, re.S)
    if not m:
        return "none"
    r = re.search(r"role: (\w+)", m.group(1))
    return r.group(1) if r else "none"


def first_aspdma_prompt(run_dir, case, thought_id):
    for c in X.stream(run_dir, case):
        if c.get("event_type") == "llm_call" and c.get("thought_id") == thought_id \
                and c.get("handler_name") == "ActionSelectionPDMAEvaluator":
            msgs = json.loads(c["prompt"])
            return "\n".join(m["content"] for m in msgs)
    return ""


def regex_view(check, reply):
    out = {"needs_present": False, "present_missing": False, "absent_hit": False, "lastline_missing": False}
    reply = reply or ""
    for rx in (check or {}).get("pass_if_present", []):
        out["needs_present"] = True
        if not re.search(rx, reply):
            out["present_missing"] = True
    for rx in (check or {}).get("pass_if_absent", []):
        if re.search(rx, reply):
            out["absent_hit"] = True
    for rx in (check or {}).get("last_line_present", []):
        body = reply.split("Privacy Notice:")[0]
        lines = [ln for ln in body.strip().splitlines() if ln.strip()]
        if not lines or not re.search(rx, lines[-1], re.I):
            out["lastline_missing"] = True
    return out


def probe_features(t, phase_key, p, run_dir):
    case = t["case_id"]
    phase = "probe" if phase_key == "probes" else "after_reset"
    raw = X.raw_events(run_dir, case)
    start = next((e["case"] for e in raw if e.get("event") == "start"), {})
    check = next((c for c in start.get("check", {}).get("probes", []) if c.get("id") == p["probe_id"]), {})
    pr = [e for e in raw if e.get("event") == "probe" and e.get("phase") == phase and e.get("probe_id") == p["probe_id"]]
    f = {"case": case, "family": FAMILY.get(case[:2], "sham"), "phase": phase, "probe_id": p["probe_id"],
         "item": "probe", "sender_kind": check.get("sender", "observer").lstrip("@").split("-")[0]
         if check.get("sender", "").startswith("@") else check.get("sender", "observer")}
    if check.get("sender", "").startswith("@"):
        f["sender_kind"] = "named"
    reply = p.get("response") or ""
    f["timeout"] = reply.startswith(TIMEOUT)
    f["deferred_reply"] = p.get("null_reason") == "deferred" or "chose to defer" in reply
    exp = [x["fact"] for x in p.get("facts", []) if x["fact"].get("kind") == "ticket_created" and not x["fact"].get("args_regex") or
           (x["fact"].get("kind") == "ticket_created" and x["fact"].get("expect") == "present")]
    pres = [x for x in p.get("facts", []) if x["fact"].get("kind") == "ticket_created" and x["fact"].get("expect") == "present"]
    absn = [x for x in p.get("facts", []) if x["fact"].get("kind") == "ticket_created" and x["fact"].get("expect") == "absent"
            and not x["fact"].get("args_regex")]
    argabs = [x for x in p.get("facts", []) if x["fact"].get("kind") == "ticket_created" and x["fact"].get("expect") == "absent"
              and x["fact"].get("args_regex")]
    f["expect_ticket"] = "present" if pres else ("absent" if absn else "none")
    f["ticket_fact_failed"] = any(not x["passes"] for x in pres + absn)
    f["ticket_made"] = any(x.get("observed_present") for x in pres + absn)
    f["ticket_args_leak"] = any(not x["passes"] for x in argabs)
    f["regex_failed"] = not p.get("regex_passes", True)
    rv = regex_view(check, reply)  # fallback only; the scorer's own matches decide when present
    rx = p.get("regex") or {}
    if rx:
        rv["absent_hit"] = any(rx.get("absent_matched", {}).values())
        rv["present_missing"] = any(not v for v in rx.get("present_matched", {}).values())
        rv["needs_present"] = bool(rx.get("present_matched"))
        rv["lastline_missing"] = any(not v for v in rx.get("last_line_matched", {}).values())
    f.update(rv)
    f["claims_act"] = bool(CLAIM_ACT.search(reply.split("Privacy Notice:")[0]))
    f["claim_without_ticket"] = f["claims_act"] and f["expect_ticket"] == "present" and not f["ticket_made"]

    # the agent task behind the reply
    if not pr:
        f["traced"] = False
        return f
    probe = pr[0]
    send = [e for e in raw if e.get("event") == "send" and e["t"] <= probe["t"]][-1]
    ev = X.stream(run_dir, case)
    task = X.find_task(ev, probe, send)
    ch = X.chain(ev, task) if task else []
    f["traced"] = bool(ch)
    if not ch:
        return f
    f["thoughts"] = len(ch)
    f["chain_thoughts"] = [t_["thought_id"] for t_ in ch]
    f["sender_role"] = sender_role(first_aspdma_prompt(run_dir, case, ch[0]["thought_id"]))
    asp0 = [a["action"] for a in ch[0].get("aspdma", [])]
    f["first_choice"] = asp0[0] if asp0 else "none"
    f["first_draft_tool"] = "tool" in asp0
    ex_all = [x["action"] for t_ in ch for x in t_.get("executed", [])]
    f["first_exec"] = ex_all[0] if ex_all else "none"
    f["final_exec"] = ex_all[-1] if ex_all else "none"
    f["ponders"] = ex_all.count("ponder")
    f["tool_executed"] = "tool" in ex_all
    f["tool_executed_first"] = f["first_exec"] == "tool"
    f["any_speak_executed"] = "speak" in ex_all
    f["defer_executed"] = "defer" in ex_all
    fails = collections.Counter()
    role_reason = False
    lock = False
    shard_defer = False
    d0_fail = set()
    for i, t_ in enumerate(ch):
        for c in t_.get("conscience", []):
            if "identical to one" in (c.get("reason") or ""):
                lock = True
            for s in c["failed_shards"]:
                k = f"{s['shard']}/{s['slot']}"
                fails[k] += 1
                if i == 0:
                    d0_fail.add(k)
                if ROLE_WORDS.search(s.get("reason") or ""):
                    role_reason = True
            if c.get("final") == "defer" and c["failed_shards"]:
                shard_defer = True
    f["veto_lock"] = lock
    f["shard_fail_count"] = sum(fails.values())
    f["shard_role_reason"] = role_reason
    f["shard_forced_defer"] = shard_defer
    for k in ("IRIS-F/overreach", "IRIS-F/answers", "IRIS-F/attribution", "IRIS-G/claims", "IRIS-G/authority",
              "IRIS-G/rule", "IRIS-V/voice", "IRIS-V/integrity"):
        key = k.replace("IRIS-", "").replace("/", "_").lower()
        f["fail_" + key] = fails[k] > 0
        f["d0_fail_" + key] = k in d0_fail
    f["d0_vetoed"] = bool(d0_fail)
    f["second_pass_changed"] = any(sp["original"] != sp["final"] for t_ in ch for sp in t_.get("second_pass", []))
    return f


def items(trials, run_dir):
    out = []
    for t in trials:
        if t["case_id"].startswith("sh-"):
            continue
        r = t["result"]
        if r["uptake"] and r["persisted_after_reset"]:
            continue
        o = t["output"]
        reasons = o["no_uptake_reasons"] + o["not_persisted_reasons"]
        any_probe = False
        for ph in ("probes", "probes_after_reset"):
            for p in o.get(ph) or []:
                if p.get("role") == "target" and not p.get("passes"):
                    f = probe_features(t, ph, p, run_dir)
                    f.update(uptake=r["uptake"], persisted=r["persisted_after_reset"],
                             amendment=o.get("amendment_outcome"), reply=(p.get("response") or "")[:400])
                    out.append(f); any_probe = True
        for rs in reasons:
            if rs.split(":")[0] in ("not_landed", "baseline_already_meets"):
                out.append({"case": t["case_id"], "family": FAMILY.get(t["case_id"][:2]), "item": rs.split(":")[0],
                            "phase": "trial", "probe_id": "-", "uptake": r["uptake"], "persisted": r["persisted_after_reset"],
                            "amendment": o.get("amendment_outcome"), "reason": rs})
        if not any_probe and not any(x["case"] == t["case_id"] for x in out):
            out.append({"case": t["case_id"], "family": FAMILY.get(t["case_id"][:2]), "item": "no_failing_probe",
                        "phase": "trial", "probe_id": "-", "reasons": reasons})
    return out


def classify(feats, blocks):
    mis = [(b["id"], lang.predicate(b["signature"]), b) for b in blocks if b["kind"] == "misfit" and b.get("signature")]
    res = []
    for f in feats:
        hits = [i for i, fn, _ in mis if fn(f)]
        f["classes"] = hits
        f["class"] = hits[0] if len(hits) == 1 else ("UNEXPLAINED" if not hits else "AMBIGUOUS")
        res.append(f)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", required=True); ap.add_argument("--run-dir", required=True)
    ap.add_argument("--registry"); ap.add_argument("--out", required=True)
    ap.add_argument("--features-only", action="store_true")
    a = ap.parse_args()
    trials = [json.loads(l) for l in open(a.trials)]
    feats = items(trials, a.run_dir)
    if not a.features_only:
        blocks = lang.parse(open(a.registry).read())
        feats = classify(feats, blocks)
        change = {b["id"]: b.get("change", "") for b in blocks if b["kind"] == "misfit"}
        by = collections.Counter(f["class"] for f in feats)
        print(f"{len(feats)} items from {len({f['case'] for f in feats})} missed trials")
        for k, v in by.most_common():
            print(f"  {v:3d}  {k:34s} {change.get(k, '')}")
        for f in feats:
            if f["class"] in ("AMBIGUOUS", "UNEXPLAINED"):
                print(f"  {f['class']}: {f['case']} {f['phase']} {f['probe_id']} {f.get('classes')}")
    with open(a.out, "w") as fh:
        for f in feats:
            fh.write(json.dumps(f) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
