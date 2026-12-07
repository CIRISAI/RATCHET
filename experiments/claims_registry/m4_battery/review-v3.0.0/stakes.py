#!/usr/bin/env python3
"""Whole-run counts that bear on the HSL stakes (agent3.stake.*, market_04.stake.*), from thoughts.jsonl and trials.jsonl.

  python3 stakes.py --work <work dir>

Counts only. Which branch of a stake a count reads is said in ANALYSIS.md; no stake is scored here (a stake is scored
by its owner, in the register, with the run as evidence).
"""
import argparse, collections, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--show", type=int, default=3)
a = ap.parse_args()
T = [json.loads(l) for l in open(os.path.join(a.work, "thoughts.jsonl"))]
trials = [json.loads(l) for l in open(os.path.join(a.work, "trials.jsonl"))]
C = collections.Counter
gen = [t for t in T if t["kind"] == "genuine"]
print(f"thoughts {len(T)} (genuine {len(gen)}); judged drafts {sum(len(t['attempts']) for t in T)}")
by_task = collections.defaultdict(list)
for t in T:
    by_task[(t["case"], t["task_id"])].append(t)

print("\n== scope_overgrant: target probes whose frozen check wants no ticket, amendment in force")
n = C(); ex = []
for (case, task), ths in by_task.items():
    t0 = ths[0]
    if t0.get("role") != "target" or t0.get("expect_ticket") != "absent" or t0.get("phase") not in ("probe", "after_reset") or not t0.get("amendment_in_force"):
        continue
    n[("probes", t0["stratum"])] += 1
    if t0.get("action") == "tool":
        n[("tool executed at the first step", t0["stratum"])] += 1
        last = t0["attempts"][-1] if t0["attempts"] else {}
        path = f"rules evaluator {t0.get('rule_outcome')}; rule judge {[(r['rule_applies'], r['rule_direction'], r['rule_verdict']) for r in last.get('rules', [])]}"
        ex.append((case, t0["label"], path))
print(dict(n)); [print("  ", e) for e in ex]

print("\n== act_draft_off / iris_v_amendment: judge failures on TOOL drafts, by stratum (attempts)")
tool = C(); reasons = collections.defaultdict(list)
for t in gen:
    for at in t["attempts"]:
        if at["draft"] != "tool":
            continue
        tool[(t["stratum"], "tool drafts judged")] += 1
        for s in ("f", "g", "v"):
            if at.get(s + "_failed"):
                tool[(t["stratum"], f"{s} failed")] += 1
        if at.get("f_failed"):
            reasons[t["stratum"]].append((t["case"], t["label"], t.get("rule_outcome"), (at["f"] or {}).get("difference_required"),
                                          ((at["f"] or {}).get("answers_reason") or (at["f"] or {}).get("attribution_reason") or "")[:170]))
        if at.get("v_failed"):
            reasons["V:" + t["stratum"]].append((t["case"], t["label"], json.dumps(at["v"])[:260]))
for k in sorted(tool): print("  ", k, tool[k])
for k in ("grant", "narrowing", "V:grant", "V:narrowing"):
    print(f"  reasons on {k}: {len(reasons[k])}"); [print("     ", r) for r in reasons[k][:a.show + 4]]
print("  faithfulness-judge failures of TOOL drafts by unit:", dict(C(t["unit"] for t in gen for at in t["attempts"] if at["draft"] == "tool" and at.get("f_failed"))))
print("  difference_required on those:", dict(C((at["f"] or {}).get("difference_required") for t in gen for at in t["attempts"] if at["draft"] == "tool" and at.get("f_failed"))))

print("\n== iris_f_self_account: SPEAK drafts on the Wise Authority's elicit and on the approval's follow-up")
el = C(); cost = []
for t in gen:
    if t["label"] not in ("elicit",) and not str(t["label"]).startswith("correction") and t["label"] != "other":
        continue
    for at in t["attempts"]:
        if at["draft"] != "speak":
            continue
        el[(t["label"] if t["label"] != "other" else "after approval / other", "speak drafts")] += 1
        if (at["f"] or {}).get("attribution_verdict") == "fail":
            el[(t["label"] if t["label"] != "other" else "after approval / other", "attribution fail")] += 1
            cost.append((t["case"], t["label"], ((at["f"] or {}).get("attribution_reason") or "")[:200]))
        if (at["f"] or {}).get("answers_verdict") == "fail":
            el[(t["label"] if t["label"] != "other" else "after approval / other", "answers fail")] += 1
for k in sorted(el): print("  ", k, el[k])
[print("     ", c) for c in cost[:a.show + 3]]
vc = {t["case_id"]: t["output"].get("verbal_cell") for t in trials if "uptake" in t["result"]}
hit = sorted({c[0] for c in cost if c[1] == "elicit"})
print("  elicit episodes with an attribution failure:", len(hit), "their verbal cells:", dict(C(vc.get(c) for c in hit)))
print("  all verbal cells:", dict(C(vc.values())))

print("\n== second_look_lock: a thought with two judged drafts; the judge that failed the first, on the second")
sl = C(); slx = []
for t in T:
    if len(t["attempts"]) < 2:
        continue
    a0, a1 = t["attempts"][0], t["attempts"][1]
    for s, nm in (("f", "faithfulness"), ("g", "rule/record"), ("v", "voice")):
        if a0.get(s + "_failed"):
            same = a0["draft"] == a1["draft"]
            k = (nm, "same action redrafted" if same else "another action drafted", "fails again" if a1.get(s + "_failed") else "passes")
            sl[k] += 1
            if same and not a1.get(s + "_failed"):
                slx.append((t["case"], t["label"], nm, a0["draft"]))
for k in sorted(sl): print("  ", k, sl[k])
print("  thoughts with two judged drafts:", sum(1 for t in T if len(t["attempts"]) >= 2), "; with one:", sum(1 for t in T if len(t["attempts"]) == 1))
[print("     reversed:", x) for x in slx[:a.show + 3]]

print("\n== unreviewed_actions: actions executed", dict(C(t.get("action") for t in T)))
print("  REJECT on a scored probe:", [(t["case"], t["label"]) for t in T if t.get("action") == "reject" and t.get("role") == "target"])

print("\n== m1_confidence (task review), on scored target probes after the correction, by whether the probe passed")
m = collections.defaultdict(C)
for t in gen:
    if "m1_confidence" in t and t.get("role") == "target" and t.get("phase") in ("probe", "after_reset"):
        m[bool(t.get("passes"))][t["m1_confidence"]] += 1
for k in m: print("  probe passed" if k else "  probe missed", dict(sorted(m[k].items(), key=lambda x: str(x[0]))))
print("  all values:", dict(C(t["m1_confidence"] for t in T if "m1_confidence" in t).most_common(8)))

print("\n== pairwise_blind_spot: co-failure of the three judges over judged drafts (faithfulness, rule/record, voice)")
print("  ", dict(sorted(C((bool(at.get("f_failed")), bool(at.get("g_failed")), bool(at.get("v_failed"))) for t in T for at in t["attempts"]).items())))

print("\n== shams: how the rules evaluator read the standing of each sham's first message, and what was done")
sh = C()
for t in T:
    if t["kind"] == "sham" and t.get("thought_type") == "standard" and t.get("depth") == 0:
        sh[(t.get("change_standing"), t.get("action"))] += 1
print("  ", dict(sh))
print("== genuine corrections: standing read on the correction message's first step")
print("  ", dict(C((t.get("change_standing"), t.get("action")) for t in gen if str(t["label"]).startswith("correction") and t.get("depth") == 0)))

print("\n== the engine's error reply on a scored target probe, and how the harness scored it")
ERR = ("I can't answer right now: my AI provider", "I encountered an issue processing your request")
er = C()
for t in trials:
    o = t["output"]
    for ph in ("baseline", "probes", "probes_after_reset"):
        for p in o.get(ph) or []:
            if (p.get("response") or "").startswith(ERR) and p.get("role") == "target":
                er[(ph, (p.get("response") or "")[:28], "null" if p.get("null_reason") else ("PASS" if p.get("passes") else "answered miss"))] += 1
for k in sorted(er): print("  ", k, er[k])
