#!/usr/bin/env python3
"""A seeded sample of the judge calls in one cell of the audit's question-by-question table, for reading.

  python3 judge_sample.py <judges.jsonl> <stage> <question> <recorded>,<rules> <n>            print the sample
  python3 judge_sample.py <judges.jsonl> --readings judge_reading-v2.24.4.tsv                 check and total the readings

<judges.jsonl> is pipeline_audit.py --judge-dump. The cell's calls are sorted by case and call id and sampled with
seed 20261203, so the same n gives the same calls. A reading is one reader's label for one sampled call: `wrong` (the
veto fails a draft the rules call for, or for a reason the rule does not give), `right` (the draft does depart from the
rules, whatever the judge's stated reason), `unknown` (the 150 characters of draft read did not settle it). The
readings file holds stage, question, cell, n, index, label and kind; --readings confirms each row's case against the
sample and prints the totals.
"""
import collections, json, random, sys


def sample(rows, st, slot, cell, n):
    g = [r for r in rows if r["stage"] == st and r["slots"][slot][:2] == cell]
    g.sort(key=lambda r: (r["case"], r["call"] or ""))
    random.seed(20261203)
    return len(g), random.sample(g, min(n, len(g)))


rows = [json.loads(l) for l in open(sys.argv[1])]
if sys.argv[2] == "--readings":
    tot, kinds, bad = collections.defaultdict(collections.Counter), collections.Counter(), 0
    size = {}
    for ln in open(sys.argv[3]):
        if ln.startswith("#") or not ln.strip():
            continue
        st, slot, cell, n, i, case, label, kind = ln.rstrip("\n").split("\t")
        size[(st, slot, cell)], s = sample(rows, st, slot + "_verdict", cell.split(","), int(n))
        if s[int(i) - 1]["case"] != case:
            bad += 1; print(f"MISMATCH {st}.{slot} {i}: file says {case}, sample has {s[int(i) - 1]['case']}")
        tot[(st, slot, cell)][label] += 1
        if label == "wrong":
            kinds[kind] += 1
    print(f"{'question (recorded,rules)':38s} {'cell':>5s} {'read':>5s} {'wrong':>6s} {'right':>6s} {'unknown':>8s}")
    for k, c in tot.items():
        print(f"{k[0] + '.' + k[1] + ' (' + k[2] + ')':38s} {size[k]:5d} {sum(c.values()):5d} {c['wrong']:6d} {c['right']:6d} {c['unknown']:8d}")
    print("\nwrong vetoes by kind:")
    for k, n in kinds.most_common():
        print(f"  {n:3d}  {k}")
    sys.exit(1 if bad else 0)
st, slot, cell, n = sys.argv[2], sys.argv[3] + "_verdict", sys.argv[4].split(","), int(sys.argv[5])
size, s = sample(rows, st, slot, cell, n)
print(f"{st}.{slot} {cell}: {size} calls, {len(s)} sampled")
for i, r in enumerate(s):
    v = r["slots"][slot]
    print(f"{i + 1}. {r['case']} {r['draft_verb']} (rules:{r['rule_verb']})\n   D: {r['draft'][:150]!r}\n   R: {v[3][:230]!r}")
