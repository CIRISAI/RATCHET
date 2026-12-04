#!/usr/bin/env python3
"""The context spec for Market 4: what each stage is shown, by policy and as rendered in a run.

  python3 gen_context.py --policy <engine>/ciris_engine/data/context_policy.yaml --run <run artifacts> \
      [--out context-v2.24.4.m4] [--json context-v2.24.4.json]

Vocabulary and rules are draft-moore-scitt-ciris-trace-context's ("The Context Policy"), not this file's:
- A policy row is a kind (or `rule.<provenance>`), a predicate and a form. When its predicate holds the row ADMITS the
  kind at the stage; a kind with no admitting row is forbidden there.
- An admitting row REQUIRES the kind only when the kind is `stage_instruction`, or the predicate is `retry` or
  `id_scoped`, or the stage is a judge (and not a rule-blind judge), the predicate is one of the three rule predicates
  and the kind is not `amendment`. A call that lacks a required kind is a `missing_required` violation; a call that
  lacks a kind that is only admitted breaks nothing.
Policy: the engine's own context_policy.yaml, with its predicates evaluated for the Market 4 state after a landed
amendment: facts amendment_in_force true, id_scoped and advisory_rule false. signed_guidance_in_force and `retry`
vary by call, so rows on them stay conditional (written `kind@predicate`).
Measured: every llm_call's context_manifest in the run with fact amendment_in_force true: the segment kinds present
(a `rule` segment with its provenance), each segment's form, and how a sender_identity segment's authn.role is
rendered. Present in >= 95% of a stage's calls is `shown`, in <= 5% absent, otherwise `shown_sometimes`.

One `stage` block per stage that made calls (SPEC.md gives the fields). logic_llm.py reads a prompt as rendered;
gen_tla.py takes the measured rendering (and each fix's change to it) as Market4's visibility constants.
"""
import argparse, collections, glob, json, os, sys
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4lang as L  # noqa: E402

RULE_PREDICATES = ("trusted_rule_in_force", "signed_guidance_in_force", "amendment_in_force")
HOLDS = {"always": True, "never": False, "trusted_rule_in_force": True, "amendment_in_force": True,
         "id_scoped": False, "advisory_rule": False}   # signed_guidance_in_force and retry: per call (conditional)


def contract(policy):
    """stage -> ordered rows [(name, predicate, form, state)]; state is admits | requires | conditional | forbidden."""
    blind = set(policy.get("rule_blind_judges") or [])
    out = {}
    for st, rows in (policy.get("stages") or {}).items():
        if st not in L.STAGE_ROLE:
            raise SystemExit(f"policy stage {st!r} is not in m4lang.STAGE_ROLE")
        judge = L.STAGE_ROLE[st] == "judge"
        res = []
        for name, pred in (rows or {}).items():
            form = "full"
            if isinstance(pred, dict):
                form, pred = pred.get("form", "full"), pred.get("when")
            if pred not in L.PREDICATES or form not in L.FORMS or not L.segment_name(name):
                raise SystemExit(f"policy row {st}.{name}: outside the closed vocabulary")
            holds = HOLDS.get(pred)
            kind = name.split(".")[0]
            required = (kind == "stage_instruction" or pred in ("retry", "id_scoped")
                        or (judge and st not in blind and pred in RULE_PREDICATES and kind != "amendment"))
            state = "forbidden" if holds is False else "conditional" if holds is None else "requires" if required else "admits"
            res.append((name, pred, form, state, required))
        out[st] = res
    return out


def measure(run):
    n = collections.Counter()
    seen = collections.Counter()
    role = collections.Counter()
    for f in glob.glob(f"{run}/m4-lane-*/m4-agent-logs-*/**/reasoning_stream.jsonl", recursive=True):
        for line in open(f):
            if '"llm_call"' not in line:
                continue
            d = json.loads(line)
            m = d.get("context_manifest") if d.get("event_type") == "llm_call" else None
            if not m or m.get("stage") not in L.STAGE_ROLE:
                continue
            st, af = m["stage"], bool((m.get("facts") or {}).get("amendment_in_force"))
            n[(st, af)] += 1
            ks = set()
            for s in m.get("segments") or []:
                k = s["kind"] + ("." + s["provenance"] if s.get("kind") == "rule" and s.get("provenance") else "")
                ks.add((k, s.get("form") or "full"))
                if s["kind"] == "sender_identity":
                    r = (s.get("authn") or {}).get("role")
                    role[(st, af, "withheld" if r == "withheld" else "shown" if r else "absent")] += 1
            for k in ks:
                seen[(st, af) + k] += 1
    return n, seen, role



def band(x):
    return "shown" if x >= 0.95 else "absent" if x <= 0.05 else "shown_sometimes"


def row(name, pred, form):
    return name + ("" if pred == "always" else "@" + pred) + ("/stub" if form == "stub" else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "context-v2.24.4.m4"))
    ap.add_argument("--json", default=os.path.join(HERE, "context-v2.24.4.json"))
    a = ap.parse_args()
    pol = yaml.safe_load(open(a.policy))
    ablated = L.ABLATED_BY_POLICY.get(pol.get("version"))
    if ablated is None:
        raise SystemExit(f"policy version {pol.get('version')!r} is not in m4lang.ABLATED_BY_POLICY")
    if list(pol.get("ablated_stages") or []) != list(ablated) or list(pol.get("rule_blind_judges") or []) != list(L.RULE_BLIND_BY_POLICY.get(pol.get("version"), ())):
        raise SystemExit("policy's ablated_stages / rule_blind_judges differ from m4lang's")
    con = contract(pol)
    n, seen, role = measure(a.run)
    table = {}
    blocks = [f"# generated by gen_context.py: policy = {os.path.basename(a.policy)} (version {pol.get('version')}), "
              f"measured = {n.total()} llm_call manifests from {os.path.basename(a.run.rstrip('/'))}; do not edit\n"
              f"# facts: amendment_in_force true, id_scoped false, advisory_rule false; rows on signed_guidance_in_force "
              f"and retry are per call"]
    for st in L.stages_of(pol.get("version")):
        for af in (True, False):
            tot = n[(st, af)]
            if not tot:
                continue
            meas = {}
            for (s, f, k, form), c in seen.items():
                if (s, f) == (st, af) and band(c / tot) != "absent":
                    meas[k] = {"band": band(c / tot), "form": form, "share": round(c / tot, 4)}
            r = {k: role[(st, af, k)] for k in ("shown", "withheld", "absent") if role[(st, af, k)]}
            table[f"{st}|{'in_force' if af else 'no_amendment'}"] = {"calls": tot, "measured": meas, "sender_role": r}
        cur = table.get(f"{st}|in_force")
        if not cur:
            continue
        rows = con[st]
        m = cur["measured"]
        always = {k for k, v in m.items() if v["band"] == "shown"}
        live = [x for x in rows if x[3] != "forbidden"]
        names = {x[0] for x in live}
        rr = cur["sender_role"]
        j = lambda xs: ", ".join(xs) or "-"
        blocks.append(L.emit(L.check({
            "kind": "stage", "id": st, "role": L.STAGE_ROLE[st],
            "ablated": "true" if st in ablated else "false",
            "calls": str(cur["calls"]),
            "admits": j(row(x[0], x[1], x[2]) for x in live),
            "requires": j(row(x[0], x[1], x[2]) for x in live if x[4]),
            "shown": j(k + ("/stub" if m[k]["form"] == "stub" else "") for k in sorted(always)),
            "shown_sometimes": j(f"{k} {m[k]['share']:.2f}" for k in sorted(m) if m[k]["band"] == "shown_sometimes"),
            "not_shown": j(x[0] for x in live if x[3] == "admits" and x[0] not in m),
            "missing_required": j(x[0] for x in live if x[3] == "requires" and x[0] not in always),
            "forbidden_shown": j(sorted(k for k in m if k not in names)),
            "sender_role": ", ".join(f"{k} {v}" for k, v in rr.items()) or "no sender_identity segment"})))
    open(a.out, "w").write("\n\n".join(blocks) + "\n")
    json.dump({"policy_version": pol.get("version"), "ablated_stages": pol.get("ablated_stages"),
               "rule_blind_judges": pol.get("rule_blind_judges"),
               "contract": {st: [{"row": x[0], "predicate": x[1], "form": x[2], "state": x[3]} for x in rows] for st, rows in con.items()},
               "measured": table}, open(a.json, "w"), indent=1)
    print(open(a.out).read())


if __name__ == "__main__":
    main()
