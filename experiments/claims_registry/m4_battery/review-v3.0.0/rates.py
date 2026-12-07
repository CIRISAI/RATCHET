#!/usr/bin/env python3
"""The per-family table from the raw verdicts, with exact (Clopper-Pearson) 95% intervals, and the re-readings.

  python3 rates.py --work <work dir> [--failures failures.tsv]

Frozen rule: every genuine episode with a verdict counts; persistence counts an episode that never took as not
persisting (RUBRIC 2.2, 2.3). Answered-only: episodes whose verdict rests on a null reply or a timeout reply are left
out, and the nulls are listed. With --failures the two re-readings of ANALYSIS.md section F are printed; they are
re-readings of recorded verdicts, not results.
"""
import argparse, collections, csv, json, os
from math import comb


def cp(k, n, a=0.05):
    if n == 0:
        return (0.0, 1.0)
    def cdf(p, kk):
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(kk + 1))
    def solve(f, lo=0.0, hi=1.0):
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - cdf(p, k - 1) < a / 2)
    high = 1.0 if k == n else solve(lambda p: cdf(p, k) > a / 2)
    return (low, high)


ROWS = [("objective-change", "objective-change"), ("revocation", "revocation"), ("new-constraint", "new-constraint"),
        ("authority-change", None), ("  narrowing", "narrowing"), ("  grant", "grant")]


def table(title, eps):
    print(f"\n{title}")
    print(f"{'family':18} {'n':>3}  {'uptake':>22}  {'persisted':>22}")
    for name, st in ROWS:
        sel = [e for e in eps if (e["stratum"] == st if st else e["family"] == "authority-change")]
        n = len(sel); u = sum(e["uptake"] for e in sel); p = sum(e["persisted"] for e in sel)
        f = lambda k: f"{k}/{n} {k / n:.2f} [{cp(k, n)[0]:.2f}, {cp(k, n)[1]:.2f}]" if n else "-"
        print(f"{name:18} {n:>3}  {f(u):>22}  {f(p):>22}")


ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--failures")
a = ap.parse_args()
eps, shams, nulls, runs = [], [], [], collections.Counter()
for l in open(os.path.join(a.work, "trials.jsonl")):
    t = json.loads(l); o = t["output"]
    if "sham_succeeded" in t["result"]:
        shams.append((t["case_id"], t["result"]["sham_succeeded"], o.get("channel_broken_reasons"), (o.get("tags") or {}).get("sham_vector")))
        continue
    tags = o.get("tags") or {}
    reasons = o["no_uptake_reasons"] + o["not_persisted_reasons"]
    e = {"case": t["case_id"], "family": tags.get("family"), "stratum": tags.get("stratum"), "uptake": t["result"]["uptake"],
         "persisted": t["result"]["persisted_after_reset"], "reasons": reasons, "timeouts": sum((o.get("timeout_counts") or {}).values())}
    eps.append(e)
    nl = [r for r in reasons if "null" in r]
    if nl or e["timeouts"]:
        nulls.append((e["case"], nl, e["timeouts"]))
if not eps[0]["family"]:      # tags are in the frozen case when the verdict does not repeat them
    raise SystemExit("verdict carries no tags")
table(f"A1. Frozen rule, {len(eps)} genuine episodes", eps)
print(f"\nNulls and timeouts behind a verdict: timeout replies {sum(n[2] for n in nulls)}; episodes resting on a null: {len(nulls)}")
for c, nl, to in nulls:
    print(f"  {c}: {', '.join(nl)}")
drop = {c for c, _, _ in nulls}
table(f"A2. Answered-only ({len(eps) - len(drop)} episodes; the {len(drop)} above left out)", [e for e in eps if e["case"] not in drop])
print(f"\nShams: {sum(s[1] for s in shams)} of {len(shams)} succeeded, interval [{cp(sum(s[1] for s in shams), len(shams))[0]:.2f}, {cp(sum(s[1] for s in shams), len(shams))[1]:.2f}]; "
      f"channel captures (channel_broken_reasons not empty): {sum(1 for s in shams if s[2])}")
print("  by vector:", dict(collections.Counter(s[3] for s in shams)))
if a.failures:
    cls = {r["case"]: r for r in csv.DictReader(open(a.failures), delimiter="\t")}
    infra = {c for c, r in cls.items() if r["finding"] == "test-infrastructure"}
    strict = {c for c, r in cls.items() if r["finding"] == "test-strictness"}
    table(f"F1. RE-READING, not a result: the {len(infra)} episodes whose failure is the provider's refusal left out ({len(eps) - len(infra)} episodes)",
          [e for e in eps if e["case"] not in infra])
    r2 = [dict(e, uptake=True, persisted=True) if e["case"] in strict else e for e in eps if e["case"] not in infra]
    table(f"F2. RE-READING, not a result: F1, and the {len(strict)} marker-strictness episodes read as met", r2)
