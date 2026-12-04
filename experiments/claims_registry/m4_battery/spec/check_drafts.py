#!/usr/bin/env python3
"""Is m4lang's vocabulary exactly the drafts' and the engine policy's?

  python3 check_drafts.py --ietf <CIRISConstitution>/ietf --policy <engine>/ciris_engine/data/context_policy.yaml

Reads the closed vocabularies out of draft-moore-scitt-ciris-trace-context (the titled tables, the facts sentence and
the CDDL), the five row types out of draft-moore-scitt-ciris-ceg, and the engine's context policy, and sets each
against the table in m4lang.py that claims to be it. Any difference is printed and the exit status is 1.
"""
import argparse, os, re, sys, yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m4lang as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ietf", required=True); ap.add_argument("--policy", required=True)
a = ap.parse_args()
ctx = open(os.path.join(a.ietf, "draft-moore-scitt-ciris-trace-context.md")).read()
ceg = open(os.path.join(a.ietf, "draft-moore-scitt-ciris-ceg.md")).read()
pol = yaml.safe_load(open(a.policy))


def table(text, title):
    """First-column code words of the table that carries {: title="..."}, and the full rows."""
    end = text.index('{: title="%s"}' % title)
    rows = []
    for ln in reversed(text[:end].rstrip().split("\n")):
        if not ln.startswith("|"):
            break
        rows.append([c.strip() for c in ln.strip("|").split("|")])
    return [r for r in reversed(rows) if r[0].startswith("`") or "`" in "".join(r[1:])]


def words(cell):
    return re.findall(r"`([a-z_.]+)`", cell)


def cddl(name):
    m = re.search(r'^%s = ((?:"[^"]+"(?:\s*/\s*)?)+)' % re.escape(name), ctx, re.M)
    return re.findall(r'"([^"]+)"', m.group(1))


bad = 0


def same(what, ours, theirs, source):
    global bad
    ours, theirs = list(ours), list(theirs)
    if sorted(ours) == sorted(theirs):
        print(f"ok    {what}: {len(ours)} names, as {source}")
    else:
        bad += 1
        print(f"DIFF  {what} against {source}: only in m4lang {sorted(set(ours) - set(theirs))}, "
              f"only in source {sorted(set(theirs) - set(ours))}")


roles = {}
for r in table(ctx, "Stages and their roles"):
    for s in words(r[1]):
        roles[s] = r[0]
same("stage roles", sorted(L.stages_of(L.CURRENT_VERSION).items()), sorted(roles.items()), "trace-context 'Stages and their roles'")
same("stages", L.stages_of(pol.get("version")), pol["stages"], "the engine policy's stages")
same("ablated stages", L.ABLATED_BY_POLICY.get(pol.get("version"), ()), pol.get("ablated_stages") or [],
     f"the engine policy (version {pol.get('version')})")
same("rule-blind judges", L.RULE_BLIND_BY_POLICY.get(pol.get("version"), ()), pol.get("rule_blind_judges") or [],
     f"the engine policy (version {pol.get('version')})")
same("segment kinds", L.SEGMENT_KINDS, [words(r[0])[0] for r in table(ctx, "Segment kinds")], "trace-context 'Segment kinds'")
pk = set(pol["kinds"]) | {"wa_guidance"}          # in the vocabulary, declared by no policy (trace-context, Kind)
same("segment kinds", L.SEGMENT_KINDS, pk, "the engine policy's kinds plus wa_guidance")
same("rule provenances", L.RULE_PROVENANCES, [words(r[0])[0] for r in table(ctx, "Rule provenance")], "trace-context 'Rule provenance'")
same("rule provenances", L.RULE_PROVENANCES, pol["rule_provenance"], "the engine policy")
same("predicates", L.PREDICATES, [words(r[0])[0] for r in table(ctx, "Policy predicates")], "trace-context 'Policy predicates'")
facts = re.search(r"^facts = \{(.*?)\}", ctx, re.S | re.M).group(1)
same("facts", L.FACTS, re.findall(r'"([a-z_]+)": bool', facts), "trace-context CDDL 'facts'")
same("forms", L.FORMS, re.findall(r'"form": ((?:"[a-z]+"(?: / )?)+)', ctx)[0].replace('"', "").split(" / "), "trace-context CDDL 'form'")
same("roles", set(L.STAGE_ROLE.values()), re.findall(r'"stage_role": (.*?),\n', ctx)[0].replace('"', "").split(" / "), "trace-context CDDL 'stage_role'")
used = set()
for st, rows in pol["stages"].items():
    for k, v in rows.items():
        used.add(v["when"] if isinstance(v, dict) else v)
        if k.split(".")[0] not in L.SEGMENT_KINDS or ("." in k and k.split(".")[1] not in L.RULE_PROVENANCES):
            bad += 1; print(f"DIFF  policy row {st}.{k} is outside m4lang's vocabulary")
if used - set(L.PREDICATES):
    bad += 1; print(f"DIFF  policy predicates outside m4lang's: {sorted(used - set(L.PREDICATES))}")
else:
    print(f"ok    every predicate the policy uses ({len(used)}) is in m4lang's")
sec = ceg[ceg.index("# The Five Row Types"):]
sec = sec[:sec.index("\n# ", 5)]
rows5 = [w for w in dict.fromkeys(re.findall(r"^([a-z_]+):\n: ", sec, re.M))]
same("row types", [v for v in L.GRAMMAR_VERBS.values() if v], rows5, "ceg 'The Five Row Types'")
print("\n%d difference(s)" % bad)
sys.exit(1 if bad else 0)
