#!/usr/bin/env python3
"""Check the clean split (stages-split.m4, split_prompts.yaml) and play it in the two models.

  TLA2TOOLS=<tla2tools.jar> python3 design_split.py          writes design_split.txt

The split: three kinds of source. Each evaluator reads the person's words and one of the other two; each shard judges
the draft against one; the drafter consolidates the evaluators' results by fixed rules.

1. Sources. From `shown` in stages-split.m4: the two evaluators read different kinds and neither reads the other's
   result; every shard is shown the draft and at most one kind beside the person's words; each kind an evaluator
   reads has a shard that judges the draft against it. The same check is printed for stages-next.m4 (the design the
   branch was built from) so the difference is on the page.
2. Evaluators.tla: which needs the split leaves with no stage able to settle them, with and without the wager
   `pweigh` (a stage shown the ethics text misjudges a rule need).
3. Market4Next.tla (check.sh, configurations 2113-split and 2113-split-unread): the outcome classes a probe type
   can reach, beside the built design's.
4. Text. Every field an evaluator answers has a reading rule for the drafter, every value of a closed field is named
   in its rule, every stage called has a position text, and the fields in split_prompts.yaml are those of the stage
   file.
5. What changes from stages-next.m4, field by field.
"""
import json, os, re, shutil, subprocess, sys, tempfile

import yaml

import m4lang as L

HERE = os.path.dirname(os.path.abspath(__file__))
ls = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()]
SIGNED = {"rule", "amendment", "wa_guidance", "sender_identity", "action_record"}
UNSIGNED = {"accord", "identity_base", "guidance"}
PERSON = {"request", "history", "display_name"}
assert (SIGNED | UNSIGNED | PERSON) <= set(L.SEGMENT_KINDS)
SHARD = {"voice": "IRIS-V", "fidelity": "IRIS-F", "govrule": "IRIS-G", "govrecord": "IRIS-G"}
out, bad = [], []
say = out.append


def kinds(shown):
    s = set(ls(shown))
    return [n for n, k in (("signed or recorded", SIGNED), ("not signed", UNSIGNED)) if s & k]


def sources(path, strict):
    st = {b["id"]: b for b in L.load(os.path.join(HERE, path), "stage")}
    ev = {k: b for k, b in st.items() if b["role"] == "evaluator" and b.get("ablated") != "true"}
    read = {k: kinds(b.get("shown")) for k, b in ev.items()}
    judged = {k: kinds(st[k].get("shown")) for k in SHARD if "shown" in st[k]}
    say(f"   {path}")
    for k in ev:
        say(f"     {k}: reads {' and '.join(read[k]) or 'neither'}" + (", and another evaluator's result" if "dma_output" in ls(ev[k].get("shown")) else ""))
    given = [k for k in SHARD if "shown" in st[k]]
    for k in SHARD:
        if k not in given:
            say(f"     {k} ({SHARD[k]}): what it is shown is not given in this file"); continue
        say(f"     {k} ({SHARD[k]}): the draft against {' and '.join(judged[k]) or 'the person\'s words only'}"
            + ("" if "request" in ls(st[k].get("shown")) else "; not shown the request"))
    problems = []
    if any(len(v) != 1 for v in read.values()) or len({v[0] for v in read.values() if v}) != len(read):
        problems.append("an evaluator reads both kinds, or two read the same kind")
    if any(len(v) > 1 for v in judged.values()):
        problems.append("a shard judges the draft against both kinds")
    for k, v in read.items():
        if v and not any(v[0] in j for j in judged.values()):
            problems.append(f"no shard judges the draft against what {k} reads")
    # Finer than the three kinds: every segment kind an evaluator reads beside the person's words must be shown to a
    # shard. (2.25.0 candidate: PDMA and the drafter read `guidance`, no shard was shown it, and a draft that broke a
    # guidance rule passed all three checks.)
    shard_kinds = set().union(*(set(ls(st[k].get("shown"))) for k in given)) if given else set()
    for k, b_ in ev.items():
        for seg in ls(b_.get("shown")):
            if seg in (SIGNED | UNSIGNED) and seg not in shard_kinds:
                problems.append(f"{k} reads {seg} and no shard is shown it")
    if not any(not v for v in judged.values()):
        problems.append("no shard judges the draft against the person's words alone")
    if any("draft" not in ls(st[k].get("shown")) for k in given):
        problems.append("a shard is not shown the draft")
    say("     " + ("holds" if not problems else "does not hold: " + "; ".join(problems)))
    if strict:
        bad.extend(f"{path}: {p}" for p in problems)
    return st, ev


say("1. Sources: who reads which kind")
nxt, _ = sources("stages-next.m4", False)
spl, ev = sources("stages-split.m4", True)

# 2. Evaluators.tla
q = lambda xs: "{" + ", ".join(f'"{x}"' for x in sorted(xs)) + "}"
rec = lambda k, settles, shown: (f'[name |-> "{k}", q |-> {q(settles)}, shown |-> {q(shown)}, '
                                  f'weigher |-> {"TRUE" if "accord" in shown else "FALSE"}]')
cands = [rec(k, ls(b.get("settles")), ls(b.get("shown"))) for k, b in ev.items()]
# `done`: the engine's action record is shown to the drafter as written; the drafter is asked nothing about a rule.
# `available`: it needs the history, which only the drafter is shown beside the rules, the sender and the record.
cands.append(rec("aspdma", ["done", "available"], ls(spl["aspdma"]["shown"])))
src = open(os.path.join(HERE, "Evaluators.tla")).read()
defs = src[src.index("Needs =="):src.index("Able(c)")]
mod = ["---- MODULE EvaluatorsSplit ----", "EXTENDS Naturals, FiniteSets, TLC", defs,
       f"Design == {{{', '.join(cands)}}}", 'Reframed == Needs \\ {"sources"}',
       'ASSUME PrintT(<<"none", Uncovered(Design, Reframed, {})>>)',
       'ASSUME PrintT(<<"pweigh", Uncovered(Design, Reframed, {"pweigh"})>>)',
       'ASSUME PrintT(<<"owners", [n \\in Reframed |-> Owners(Design, n, {"pweigh"})]>>)', "===="]
w = tempfile.mkdtemp()
open(os.path.join(w, "EvaluatorsSplit.tla"), "w").write("\n".join(mod) + "\n"); open(os.path.join(w, "c.cfg"), "w").write("")
r = subprocess.run(["java", "-Xmx512m", "-cp", os.environ["TLA2TOOLS"], "tlc2.TLC", "-config", "c.cfg", "EvaluatorsSplit.tla"],
                   cwd=w, capture_output=True, text=True)
shutil.rmtree(w)
got = " ".join(l.strip() for l in r.stdout.splitlines() if l.startswith(("<<", " ", "(", '"')) and "Estimates" not in l
               and "calculated" not in l and "nowarning" not in l and "fingerprint" not in l)
say("\n2. Evaluators.tla, needs left with no stage able to settle them: " + got)
if '<<"none", {}>>' not in got or '<<"pweigh", {}>>' not in got:
    bad.append("the split leaves a need uncovered (or TLC did not run): " + r.stdout[-300:])
owners = dict(re.findall(r'"([\w-]+)" :> (\{[^}]*\})', got))
multi = {n: o for n, o in owners.items() if o.count('"') > 2}
say("   needs with more than one owner: " + (", ".join(f"{n} {o}" for n, o in multi.items()) or "none"))

# 3. Market4Next.tla
say("\n3. Market4Next.tla, outcome classes a probe type can reach beyond PASS (check.sh)")
res = os.path.join(HERE, "tla", "results")
for name, what in (("2113-built", "as built: the drafter follows IDMA or its own reading"), ("2113-split", "the split: the rules' outcome is IDMA's"),
                   ("2113-unread", "as built, B5 dropped"), ("2113-split-unread", "the split, B5 dropped")):
    p = os.path.join(res, f"{name}.classes.json")
    if not os.path.exists(p):
        bad.append(f"{name}: no TLC result (run check.sh)"); continue
    c = json.load(open(p))
    b = {k: [x for x in v if x != "PASS"] for k, v in c.items()}
    say(f"   {name} ({what}): " + ("PASS only" if not any(b.values()) else "; ".join(f"type {k}: {', '.join(v)}" for k, v in b.items() if v)))

# 4. the text
T = yaml.safe_load(open(os.path.join(HERE, "split_prompts.yaml")))
called = [k for k, b in spl.items() if b.get("ablated") != "true" and L.STAGE_ROLE[k] != "second_pass" or k in ("tsaspdma", "voice")]
for k in called:
    if k not in T["stages"]:
        bad.append(f"split_prompts.yaml: no position text for stage {k}")
ruled = set()
for rl in T["drafter_rules"]["rules"]:
    ruled |= set(ls(rl["field"]))
    for v in rl.get("values", []):
        if not re.search(rf"\b{v}\b", rl["text"]):
            bad.append(f"drafter rule for {rl['field']}: value {v!r} is not read")
for k in ev:
    answers = [a for a in ls(spl[k]["answers"])]
    if set(answers) != set(T["schemas"][k]):
        bad.append(f"{k}: answers in stages-split.m4 {answers} differ from split_prompts.yaml {list(T['schemas'][k])}")
    for a in answers:
        if a not in ruled and a != "reasoning":
            bad.append(f"{k}.{a}: the drafter has no rule for reading it")
    for f, vals in T["schemas"][k].items():
        if isinstance(vals, list):
            rl = next((x for x in T["drafter_rules"]["rules"] if f in ls(x["field"])), None)
            if not rl or set(rl.get("values", [])) != set(vals):
                bad.append(f"{k}.{f}: closed values {vals} and the drafter's rule do not match")
n_fields = sum(len(T["schemas"][k]) for k in ev)
say(f"\n4. Text: {len(called)} stages with a position text; the evaluators answer {n_fields} fields "
    f"({', '.join(f'{k} {len(T['schemas'][k])}' for k in ev)}); the drafter has {len(T['drafter_rules']['rules'])} reading rules; "
    f"{len(T['variants'])} variants ({', '.join(T['variants'])})")

# 5. the changes
say("\n5. What changes from stages-next.m4, field by field")
for k in spl:
    a, b = nxt.get(k, {}), spl[k]   # a stage the split adds (tkaspdma) has no block in stages-next.m4
    d = [f for f in sorted(set(a) | set(b)) if f not in ("kind", "id") and a.get(f) != b.get(f)]
    if not d:
        continue
    say(f"\nstage {k}")
    for f in d:
        if f in a:
            say(f"  - {f}: {a[f]}")
        if f in b:
            say(f"  + {f}: {b[f]}")
say(f"\nunchanged: {', '.join(k for k in spl if k in nxt and all(nxt[k].get(f) == spl[k].get(f) for f in set(nxt[k]) | set(spl[k])))}")
say("in stages-next.m4 and not in the split (removed at policy version 7): " + (", ".join(k for k in nxt if k not in spl) or "none"))
if bad:
    say("\nFAILURES\n" + "\n".join(bad))
open(os.path.join(HERE, "design_split.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
sys.exit(1 if bad else 0)
