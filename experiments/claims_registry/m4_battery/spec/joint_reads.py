#!/usr/bin/env python3
"""Joint reads: what reaches a stage through other stages' outputs, and which sets of stages are read together.

  python3 joint_reads.py --policy <engine>/ciris_engine/data/context_policy.yaml      writes joint_reads.txt

A context policy row says what one stage is shown. That is a statement about one reader. This check works out, from
the rows alone, what the rows do not say one at a time (the Holon session's items 10 and 11, 2026-12-04: certify the
joint read, not each reader):

1. Carriers. Four segment kinds are another stage's words, not a source: `dma_output` (an evaluator's answer),
   `draft` (the drafter's or a second pass's), `conscience_feedback` (a judge's, on a retry), and across thoughts
   `action_record`, `tool_output` and `history` (what an earlier released action left). A stage shown a carrier reads
   whatever its writer read.
2. Reach. For each stage and each source kind it is not shown in full: the shortest chain of carriers by which a
   stage that is shown the kind in full can pass a reading of it on. "Not shown" is then one of: reached within the
   thought, reached only on a retry, reached only across thoughts, or closed (no chain).
3. Each stage's read. `single`: it is shown no other stage's words within the thought. Otherwise the set of stages
   whose words it is shown, in pipeline order, and the source kinds that set holds in full and the reader is not shown.
4. Sets. Every pair of called stages, and the whole pipeline: the kinds the set holds in full between them that no one
   member holds, and the stages that read the whole set (a set nobody reads together is listed as such).
5. Against the split (stages-split.m4): a carrier the split shows a stage with no stage feeding it, or a feed the
   policy's row does not admit, is a failure. A carrier the policy admits and the split does not use is listed; a
   row admits, it does not require.

All of it is proved for the model: it is what the rows permit. That any content passes along a chain, or that a set's
outputs together determine something no member's does, is not shown here; that is a measurement on calls.
"""
import argparse, itertools, os, sys

import yaml

import m4lang as L

HERE = os.path.dirname(os.path.abspath(__file__))
ls = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()]
SYSTEM = {"stage_instruction", "schema_instruction", "pipeline_position"}      # the stage's own text, not a source
WITHIN = {"dma_output": "evaluator", "draft": ("drafter", "second_pass"), "conscience_feedback": "judge"}
ACROSS = ("action_record", "tool_output", "history")                           # left by an earlier released action
ORDER = {"evaluator": 1, "drafter": 2, "second_pass": 3, "judge": 4}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--policy", required=True); a = ap.parse_args()
    pol = yaml.safe_load(open(a.policy))
    ver = pol.get("version")
    out, bad = [], []
    say = out.append
    # `ablated_stages` says a stage's untrusted kinds reach it as stubs, not that it is not called: the voice stage is
    # ablated and runs (16 voice calls in the mock pair nc04-mock2 on 103ee842c). Which stages the pipeline calls is
    # stages-split.m4's to say; a policy row with no block there (csdma, dsdma before version 7) is not called.
    spl = {b["id"]: b for b in L.load(os.path.join(HERE, "stages-split.m4"), "stage")}
    ablated = set(pol.get("ablated_stages") or [])
    uncalled = [s for s in pol["stages"] if s not in spl]
    stages = [s for s in pol["stages"] if s in spl]
    role = {s: L.STAGE_ROLE[s] for s in pol["stages"]}
    # what each stage is shown, by kind: (form, predicate). rule.signed_guidance and rule.amendment are both `rule`.
    shown = {}
    for s in stages:
        row = {}
        for k, v in pol["stages"][s].items():
            kind = k.split(".")[0]
            when, form = (v.get("when"), v.get("form", "full")) if isinstance(v, dict) else (v, "full")
            if when == "never" or kind in SYSTEM:
                continue
            old = row.get(kind)
            row[kind] = (form, "always" if (old and old[1] == "always") or when == "always" else when)
        shown[s] = row
    full = {s: {k for k, (f, w) in r.items() if f == "full"} for s, r in shown.items()}
    sources = sorted(set().union(*full.values()) - set(WITHIN))
    say(f"context policy version {ver} ({os.path.basename(a.policy)}); stages called: {', '.join(stages)}"
        + (f"; with a row and not called: {', '.join(uncalled)}" if uncalled else "")
        + (f"; untrusted kinds as stubs at: {', '.join(sorted(ablated & set(stages)))}" if ablated & set(stages) else ""))

    # 1. carrier edges within a thought: writer -> reader, labelled (carrier, predicate)
    # A stage whose answer goes only to the engine (the task-complete review) writes nothing another stage reads.
    silent = {w for w in stages if w in spl and ls(spl[w].get("feeds")) == ["engine"] and role[w] != "judge"}

    def writers(c, t):
        """Stages whose words a reader t shown carrier c may be reading. The policy names the carrier, not the writer,
        so this is every stage of a role that writes it and runs before t. The drafter's choice reaches a second pass
        as `dma_output` (measured: msaspdma and dsaspdma manifests of v2250l-smoke carry dma_output and no draft)."""
        r = WITHIN[c]; r = (r,) if isinstance(r, str) else r
        ws = [w for w in stages if role[w] in r]
        if c == "dma_output" and ORDER[role[t]] > ORDER["drafter"]:
            ws += [w for w in stages if role[w] == "drafter"]
        if c != "conscience_feedback":
            ws = [w for w in ws if ORDER[role[w]] < ORDER[role[t]] or (role[w] == role[t] == "evaluator")]
        return [w for w in ws if w != t and w not in silent]
    edges = {}
    for t in stages:
        for c in WITHIN:
            if c in shown[t]:
                for w in writers(c, t):
                    edges.setdefault((w, t), (c, shown[t][c][1]))
    say("\n1. Carriers the rows admit within a thought (reader: carrier from writers)")
    say("   A row names the carrier and not the writer. Each line is every stage whose words the row lets through, an upper")
    say("   bound. pdma: the policy file's comment says its dma_output is its own earlier result on a re-run; the row does")
    say("   not say so, and no pdma call of the v2250l-smoke manifests carries dma_output.")
    for t in sorted(stages, key=lambda x: (ORDER[role[x]], x)):
        by = {}
        for (w, r), (c, when) in edges.items():
            if r == t:
                by.setdefault((c, when), []).append(w)
        for (c, when), ws in sorted(by.items()):
            say(f"   {t}: {c} from {', '.join(sorted(ws, key=lambda x: (ORDER[role[x]], x)))}" + ("" if when == "always" else f"  (on {when})"))
    across = {t: [c for c in ACROSS if c in shown[t]] for t in stages}

    # 2. reach
    def chains(k, t, retry):
        """Shortest chain from a stage shown k in full to t, over edges (retry edges only if retry)."""
        best, front, seen = None, [(t,)], {t}
        while front and best is None:
            nxt = []
            for path in front:
                for (w, r), (c, when) in edges.items():
                    if r != path[0] or w in seen or (when == "retry" and not retry):
                        continue
                    p = (w,) + path
                    if k in full[w]:
                        best = p; break
                    seen.add(w); nxt.append(p)
                if best:
                    break
            front = nxt
        return best
    say("\n2. Reach: a source kind a stage is not shown in full, and how a reading of it can still arrive")
    reach = {}
    for t in stages:
        for k in sources:
            if k in full[t]:
                continue
            form = "shown as a stub; " if k in shown[t] else ""
            c1, c2 = chains(k, t, False), chains(k, t, True)
            if c1:
                how = "within the thought: " + " -> ".join(c1)
            elif c2:
                how = "on a retry only: " + " -> ".join(c2)
            elif across[t]:
                how = f"across thoughts only (it is shown {', '.join(across[t])}, which an earlier action left)"
            else:
                how = "closed: no chain"
            reach[(t, k)] = how
    for t in stages:
        by = {}
        for k in sources:
            if (t, k) in reach:
                by.setdefault(("shown as a stub; " if k in shown[t] else "") + reach[(t, k)], []).append(k)
        for how, ks in by.items():
            say(f"   {t}: {', '.join(ks)}: {how}")
    blind = [j for j in (pol.get("rule_blind_judges") or []) if j in stages]
    for j in blind:
        say(f"   rule-blind judge {j}: `rule` is not in its row; a reading of it arrives {reach.get((j, 'rule'), 'never')}")

    # 3. each stage's read
    say("\n3. Each stage's read")
    reads = {}
    for t in sorted(stages, key=lambda s: (ORDER[role[s]], s)):
        ws = sorted({w for (w, r), (c, when) in edges.items() if r == t and when != "retry"}, key=lambda s: (ORDER[role[s]], s))
        wr = sorted({w for (w, r), (c, when) in edges.items() if r == t and when == "retry"} - set(ws), key=lambda s: (ORDER[role[s]], s))
        reads[t] = ws
        if not ws and not wr:
            say(f"   {t}: single" + (f" within the thought; across thoughts it is shown {', '.join(across[t])}" if across[t] else ""))
            continue
        held = sorted(set().union(*[full[w] for w in ws]) & set(sources) - full[t]) if ws else []
        say(f"   {t}: joint, the words of [{', '.join(ws)}] in that order" + (f", and on a retry [{', '.join(wr)}]" if wr else "")
            + (f"; that set is shown in full and {t} is not: {', '.join(held)}" if held else "; that set is shown nothing in full that it is not"))

    # 4. sets
    say("\n4. Sets of stages: what the set is shown in full between its members that no one member is, and who reads the whole set")
    def readers(S):
        return [t for t in stages if t not in S and all((w, t) in edges for w in S)] + (["engine"] if all(role[w] == "judge" for w in S) else [])
    n = 0
    for S in itertools.combinations(sorted(stages, key=lambda s: (ORDER[role[s]], s)), 2):
        u = set().union(*[full[s] for s in S]) & set(sources)
        only = [k for k in sorted(u) if sum(k in full[s] for s in S) == 1]
        if all(full[s] & set(sources) < u for s in S) and readers(S):
            n += 1
            say(f"   {{{', '.join(S)}}}: split between them: {', '.join(only)}; read together by {', '.join(readers(S))}")
    say(f"   {n} pairs are read together by some stage and hold between them more than either member")
    allu = set().union(*full.values()) & set(sources)
    whole = [t for t in stages if full[t] & set(sources) == allu]
    say(f"   the whole pipeline is shown, between its stages: {', '.join(sorted(allu))}")
    say("   stages shown all of that in full themselves: " + (", ".join(whole) or "none"))
    say("   the three shards' verdicts (four judging stages) are read together only by the engine, which is not a stage and has no row")

    # 5. against the split
    say("\n5. Against stages-split.m4")
    for t in stages:
        if t not in spl or "shown" not in spl[t]:
            continue
        for c in WITHIN:
            fed = [w for w in spl if w in stages and t in ls(spl[w].get("feeds")) and role[w] in ((WITHIN[c],) if isinstance(WITHIN[c], str) else WITHIN[c])]
            if c in ls(spl[t]["shown"]) and not fed and c != "conscience_feedback":
                bad.append(f"the split shows {t} {c} and no stage feeds it")
            if c in ls(spl[t]["shown"]) and c not in shown[t]:
                bad.append(f"the split shows {t} {c}; the policy's row does not admit it")
            if c in shown[t] and c not in ls(spl[t]["shown"]):
                say(f"   the policy admits {c} for {t} ({shown[t][c][1]}); the split does not show it. Admitted, not required")
    for w in spl:
        for t in ls(spl[w].get("feeds")):
            if w in stages and t in stages and (w, t) not in edges and not any(f"shows {t} " in x for x in bad):
                bad.append(f"the split has {w} feeding {t}; no carrier in {t}'s policy row takes a {role[w]}'s words")
    say("   " + ("consistent" if not bad else "FAILURES\n   " + "\n   ".join(bad)))
    open(os.path.join(HERE, "joint_reads.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
