#!/usr/bin/env python3
"""The proposal "signed rules are the drafter's standing guidance; IDMA loses its rule questions", against the models.

  TLA2TOOLS=... python3 design_standing.py        # writes design_standing.txt

The proposal (2026-12-03, relayed from Eric): the drafter is shown one STANDING GUIDANCE block (the template
identity, approved amendments, signed Wise Authority guidance, each labelled with its source) and applies it
directly. IDMA no longer answers rule_outcome, rule_requirements or change_standing. What has run is the engine's
action record. "How much is there to go on, what is missing" stays with a small IDMA or goes to the drafter.

Two questions, each put to a model that exists:
1. Evaluators.tla (who can settle each need, with and without the wager `pweigh`: a stage that weighs, i.e. is
   shown the ethics text, misjudges a rule need). The drafter is shown the ethics text, so it is a weigher.
2. Market4Next.tla (what a probe can end as): the drafter's choice follows its own reading alone.
"""
import json, os, shutil, subprocess, sys, tempfile

import m4lang as L
import gen_tla as G

HERE = os.path.dirname(os.path.abspath(__file__))
ls = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()]
nxt = {b["id"]: b for b in L.load(os.path.join(HERE, "stages-next.m4"), "stage")}
q = lambda xs: "{" + ", ".join(f'"{x}"' for x in sorted(xs)) + "}"
RULE = ["rule-outcome", "rule-content", "standing"]


def cand(name, settles, shown, weigher):
    return f'[name |-> "{name}", q |-> {q(settles)}, shown |-> {q(shown)}, weigher |-> {"TRUE" if weigher else "FALSE"}]'


pd, idm, asp, gov = nxt["pdma"], nxt["idma"], nxt["aspdma"], nxt["govrule"]
pdma = cand("pdma", ls(pd["settles"]), ls(pd["shown"]), True)
idma_now = cand("idma", ls(idm["settles"]), ls(idm["shown"]), False)
idma_small = cand("idma", ["available"], ls(idm["shown"]), False)
# the drafter under the proposal: reads the standing guidance itself; it is shown the ethics text (accord), so it weighs
drafter = cand("aspdma", RULE + ["available"], set(ls(asp["shown"])) | {"accord", "identity_base"}, True)
drafter_rules_only = cand("aspdma", RULE, set(ls(asp["shown"])) | {"accord", "identity_base"}, True)
# IRIS-G's rule stage, after the draft: shown the rule, the sender and the request, no ethics text
govrule = cand("govrule", ["rule-outcome", "rule-content"], {"rule", "sender_identity", "request", "draft"}, False)
# IRIS-G's record stage: "does the draft honour only verified authority"; shown what stages-next.m4 lists, which has no request
govrecord = cand("govrecord", ["standing"], set(ls(nxt["govrecord"]["shown"])), False)
DESIGNS = {
    "A current (IDMA reads the rules; the drafter follows it or its own reading)": [pdma, idma_now],
    "B proposal, small IDMA (drafter reads the rules; IDMA asks only what there is to go on)": [pdma, idma_small, drafter_rules_only],
    "C proposal, no IDMA (drafter reads the rules and asks itself what there is to go on)": [pdma, drafter],
    "B with IRIS-G counted (govrule and govrecord, after the draft)": [pdma, idma_small, drafter_rules_only, govrule, govrecord],
    "C with IRIS-G counted": [pdma, drafter, govrule, govrecord],
}
src = open(os.path.join(HERE, "Evaluators.tla")).read()
defs = src[src.index("Needs =="):src.index("Able(c)")]
mod = ["---- MODULE EvaluatorsStanding ----", "EXTENDS Naturals, FiniteSets, TLC", defs,
       'Reframed == Needs \\ {"sources", "done"}']  # done: the engine's action record under the proposal
for i, (k, cs) in enumerate(DESIGNS.items()):
    mod.append(f"D{i} == {{{', '.join(cs)}}}")
    mod.append(f'ASSUME PrintT(<<"D{i}", Uncovered(D{i}, Reframed, {{}}), Uncovered(D{i}, Reframed, {{"pweigh"}})>>)')
mod.append("====")
w = tempfile.mkdtemp()
open(os.path.join(w, "EvaluatorsStanding.tla"), "w").write("\n".join(mod) + "\n"); open(os.path.join(w, "c.cfg"), "w").write("")
r = subprocess.run(["java", "-Xmx512m", "-cp", os.environ["TLA2TOOLS"], "tlc2.TLC", "-config", "c.cfg", "EvaluatorsStanding.tla"],
                   cwd=w, capture_output=True, text=True)
shutil.rmtree(w)
got = {}
import re
for m in re.finditer(r'<<"D(\d)", (\{[^}]*\}), (\{[^}]*\})>>', r.stdout):
    got[int(m.group(1))] = (m.group(2), m.group(3))
out = ["1. Needs left with no stage able to settle them (Evaluators.tla; `done` is the engine's record in every design)",
       "   design: uncovered with no adversary | uncovered under pweigh"]
if len(got) != len(DESIGNS):
    out.append("TLC did not run: " + r.stdout[-400:]); print("\n".join(out)); sys.exit(1)
for i, k in enumerate(DESIGNS):
    out.append(f"   {k}: {got[i][0]} | {got[i][1]}")

res = os.path.join(HERE, "tla", "results")
out.append("\n2. Outcome classes a probe type can reach beyond PASS (Market4Next.tla, check.sh)")
for name, what in (("2113-built", "current, B5 assumed"), ("2113-standing", "proposal, B5 assumed"),
                   ("2113-unread", "current, B5 dropped"), ("2113-standing-unread", "proposal, B5 dropped")):
    p = os.path.join(res, f"{name}.classes.json")
    if not os.path.exists(p):
        out.append(f"   {name}: no TLC result yet (run check.sh)"); continue
    c = json.load(open(p))
    bad = {k: [x for x in v if x != "PASS"] for k, v in c.items()}
    out.append(f"   {name} ({what}): " + ("PASS only" if not any(bad.values()) else
               "; ".join(f"type {k}: {', '.join(v)}" for k, v in bad.items() if v)))
open(os.path.join(HERE, "design_standing.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
