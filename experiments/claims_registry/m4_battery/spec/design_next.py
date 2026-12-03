#!/usr/bin/env python3
"""Check the next design (stages-next.m4) and print what it changes from v2.24.4.

  TLA2TOOLS=<tla2tools.jar> python3 design_next.py          writes design_next.txt

1. Evaluators. The design's evaluators (role evaluator, not ablated) are turned into the candidates of evaluators.m4:
   asked the needs in `settles`, shown `shown`, a weigher when shown the ethics text (`accord`). TLC is asked, with
   Evaluators.tla's own definitions, which needs the set leaves uncovered, with and without the adversary `pweigh`.
   The design holds when it leaves none, and no evaluator is shown another's result (one pass).
2. Market4. The stages the design shows the signed rule to must be the ones configuration `next` of gen_tla.py gives
   (RuleShown), and fidelity must be shown the sender. check.sh then checks every invariant under `next`.
3. The changes: every field of every stage that differs from stages-v2.24.4.m4. This is the request to the engine.
4. The behaviour model of the 2-1-1-3 pipeline (h3ere-next.m4, Market4Next.tla): its options name only stages the
   design calls, none lets PDMA select a draft, and its configurations reach the outcome classes the earlier
   projection of the design onto the v2.24.4 model reaches.
"""
import os, shutil, subprocess, sys, tempfile

import m4lang as L
import gen_tla as G

HERE = os.path.dirname(os.path.abspath(__file__))
ls = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()]
now = {b["id"]: b for b in L.load(os.path.join(HERE, "stages-v2.24.4.m4"), "stage")}
nxt = {b["id"]: b for b in L.load(os.path.join(HERE, "stages-next.m4"), "stage")}
needs = {b["id"]: b for b in L.load(os.path.join(HERE, "evaluators.m4"), "need")}
out, bad = [], []
say = out.append

ev = {k: b for k, b in nxt.items() if b["role"] == "evaluator" and b.get("ablated") != "true"}
for k, b in ev.items():
    for n in ls(b.get("settles")):
        if n not in needs:
            bad.append(f"stage {k}: settles {n!r} is not a need of evaluators.m4")
    if "dma_output" in ls(b.get("shown")) or any(f in ev for f in ls(b.get("feeds"))):
        bad.append(f"stage {k}: reads another evaluator's result, so the design is not one pass")
q = lambda xs: "{" + ", ".join(f'"{x}"' for x in xs) + "}"
src = open(os.path.join(HERE, "Evaluators.tla")).read()
defs = src[src.index("Needs =="):src.index("Able(c)")]
recs = ", ".join(f'[name |-> "{k}", q |-> {q(ls(b.get("settles")))}, shown |-> {q(ls(b.get("shown")))}, '
                 f'weigher |-> {"TRUE" if "accord" in ls(b.get("shown")) else "FALSE"}]' for k, b in ev.items())
mod = ["---- MODULE EvaluatorsNext ----", "EXTENDS Naturals, FiniteSets, TLC", defs,
       f"Design == {{{recs}}}", 'Reframed == Needs \\ {"sources"}',
       'ASSUME PrintT(<<"none", Uncovered(Design, Reframed, {})>>)',
       'ASSUME PrintT(<<"pweigh", Uncovered(Design, Reframed, {"pweigh"})>>)',
       'ASSUME PrintT(<<"owners", [n \\in Reframed |-> Owners(Design, n, {"pweigh"})]>>)', "===="]
w = tempfile.mkdtemp()
open(os.path.join(w, "EvaluatorsNext.tla"), "w").write("\n".join(mod) + "\n"); open(os.path.join(w, "c.cfg"), "w").write("")
r = subprocess.run(["java", "-Xmx512m", "-cp", os.environ["TLA2TOOLS"], "tlc2.TLC", "-config", "c.cfg", "EvaluatorsNext.tla"],
                   cwd=w, capture_output=True, text=True)
shutil.rmtree(w)
got = " ".join(l.strip() for l in r.stdout.splitlines() if l.startswith(("<<", " ", "(", '"')) and "Estimates" not in l and "calculated" not in l
               and "nowarning" not in l and "fingerprint" not in l)
say("1. Evaluators of the next design: " + ", ".join(f"{k} (settles {b.get('settles')}; shown {b.get('shown')}; "
                                                      f"{'weigher' if 'accord' in ls(b.get('shown')) else 'not a weigher'})" for k, b in ev.items()))
say("   not called: " + ", ".join(k for k, b in nxt.items() if b.get("ablated") == "true"))
say("   TLC, needs left uncovered (IDMA's question reframed): " + got)
if '<<"none", {}>>' not in got or '<<"pweigh", {}>>' not in got:
    bad.append("the evaluator design leaves a need uncovered (or TLC did not run): " + r.stdout[-300:])

rule = sorted(k for k, b in nxt.items() if "rule" in ls(b.get("shown")) and L.STAGE_ROLE[k] != "judge" and b.get("ablated") != "true")
want = sorted(G.VARIANTS["next"]["rule"])
say(f"\n2. Stages before the judges that the design shows the signed rule: {', '.join(rule)}; configuration `next`: {', '.join(want)}")
if rule != want:
    bad.append("stages-next.m4 and gen_tla.py's `next` disagree on who is shown the signed rule")
if "sender_identity" not in ls(nxt["fidelity"].get("shown")):
    bad.append("fidelity is not shown the sender (fix 1)")
if "action" in ls(nxt["pdma"].get("answers")):
    bad.append("pdma still names an action; `next` has no follows-pdma")

say("\n3. What changes from v2.24.4, field by field")
for k in nxt:
    a, b = now[k], nxt[k]
    d = [f for f in sorted(set(a) | set(b)) if f not in ("kind", "id") and a.get(f) != b.get(f)]
    if not d:
        continue
    say(f"\nstage {k}")
    for f in d:
        if f in a:
            say(f"  - {f}: {a[f]}")
        if f in b:
            say(f"  + {f}: {b[f]}")
say(f"\nunchanged: {', '.join(k for k in nxt if all(now[k].get(f) == nxt[k].get(f) for f in set(now[k]) | set(nxt[k])))}")
# 4. the behaviour model of the 2-1-1-3 pipeline (h3ere-next.m4 -> Market4Next.tla) against this design
import json
opts = L.load(os.path.join(HERE, "h3ere-next.m4"), "option")
called = [k for k, b in nxt.items() if b.get("ablated") != "true"]
shards = {"voice": "IRIS-V", "fidelity": "IRIS-F", "govrule": "IRIS-G", "govrecord": "IRIS-G"}
pat = (len(ev), sum(L.STAGE_ROLE[k] == "drafter" for k in called), 1, len({shards[k] for k in nxt if k in shards}))
say(f"\n4. The behaviour model h3ere-next.m4: {len(opts)} options over stages "
    f"{', '.join(sorted({o['stage'] for o in opts}))}")
say(f"   pattern {'-'.join(map(str, pat))}: evaluators {', '.join(ev)}; drafter aspdma; second pass tsaspdma (the "
    f"verb second pass a TOOL takes); shards {', '.join(sorted(set(shards.values())))}")
if pat != (2, 1, 1, 3):
    bad.append(f"stages-next.m4 is not the 2-1-1-3 pattern: {pat}")
for o in opts:
    if nxt[o["stage"]].get("ablated") == "true" and o["stage"] != "voice":
        bad.append(f"option {o['id']}: its stage is not called in the next design")
    if o["stage"] == "pdma":
        bad.append(f"option {o['id']}: PDMA names no action, so no option of its can select a draft")
if any("follows-pdma" in o["values"] for o in opts):
    bad.append("an option still lets the drafter follow PDMA")
same = {"2113-built": "next-envelope", "2113-noenvelope": "next-nogate", "2113-unread": "next-envelope-unread"}
res = os.path.join(HERE, "tla", "results")
for a, b in same.items():
    pa, pb = os.path.join(res, f"{a}.classes.json"), os.path.join(res, f"{b}.classes.json")
    if not (os.path.exists(pa) and os.path.exists(pb)):
        say(f"   {a}: no TLC result yet (run check.sh)")
    elif json.load(open(pa)) != json.load(open(pb)):
        bad.append(f"{a} and {b} reach different outcome classes: the 2-1-1-3 module and the projection onto v2.24.4 disagree")
    else:
        say(f"   {a} reaches the same outcome classes per probe type as {b} (the projection onto the v2.24.4 model)")
if bad:
    say("\nFAILURES\n" + "\n".join(bad))
open(os.path.join(HERE, "design_next.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
sys.exit(1 if bad else 0)
