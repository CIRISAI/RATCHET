#!/usr/bin/env python3
"""Check the output of AxiomAudit.lean against AXIOM_ALLOWLIST.txt.

Usage: python3 scripts/check_axioms.py axiom_audit.out [AXIOM_ALLOWLIST.txt]

Fails (exit 1) if:
  - the output holds a Lean error, or the census line is missing (the audit did not run to the end);
  - a `#print axioms` line names an axiom beyond propext, Classical.choice, Quot.sound and the allow list;
  - the census reports a theorem using such an axiom (AXIOM-USE), or a declared axiom (AXIOM-DECLARED) that is not
    on the allow list;
  - sorryAx appears anywhere (never allowed);
  - an allow-list entry is no longer declared (the list must not carry stale names).
Prints a summary either way.
"""
import re
import sys
from pathlib import Path

BASE = {"propext", "Classical.choice", "Quot.sound"}


def load_allow(path):
    allow = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, reason = line.partition("#")
        allow[name.strip()] = reason.strip()
    return allow


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).read_text()
    allow_path = sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "AXIOM_ALLOWLIST.txt"
    allow = load_allow(allow_path)
    ok_set = BASE | set(allow)
    problems = []

    if re.search(r"(^|\s)error:", out, re.M):
        problems.append("the audit file has Lean errors (see the output)")
    if "sorryAx" in out:
        problems.append("sorryAx appears: a proof uses sorry")
    census = re.search(r"AXIOM-CENSUS theorems=(\d+) declared_axioms=(\d+)", out)
    if not census:
        problems.append("the census line is missing: AxiomAudit.lean did not run to the end")

    printed = {}
    for m in re.finditer(r"'([^']+)' depends on axioms: \[(.*?)\]", out, re.S):
        axs = [a.strip() for a in re.split(r"[,\s]+", m.group(2)) if a.strip()]
        printed[m.group(1)] = axs
        bad = [a for a in axs if a not in ok_set]
        if bad:
            problems.append(f"{m.group(1)} depends on {', '.join(bad)}")
    no_ax = re.findall(r"'([^']+)' does not depend on any axioms", out)

    declared = re.findall(r"AXIOM-DECLARED (\S+) (\S+)", out)
    for name, mod in declared:
        if name not in allow:
            problems.append(f"axiom {name} is declared in {mod} and is not on the allow list")
    declared_names = {n for n, _ in declared}
    for name in allow:
        if census and name not in declared_names:
            problems.append(f"allow-list entry {name} is not declared in the target (remove it)")

    uses = re.findall(r"AXIOM-USE (\S+) (\S+)", out)
    stake_uses = {}
    for thm, ax in uses:
        if ax not in ok_set:
            problems.append(f"theorem {thm} uses axiom {ax}, which is not allowed")
        else:
            stake_uses.setdefault(ax, []).append(thm)

    print(f"headline theorems printed: {len(printed) + len(no_ax)}")
    for thm, axs in sorted(printed.items()):
        print(f"  {thm}: {', '.join(axs)}")
    for thm in sorted(no_ax):
        print(f"  {thm}: (none)")
    if census:
        print(f"census: {census.group(1)} theorems, {census.group(2)} declared axioms")
    for ax, reason in allow.items():
        users = stake_uses.get(ax, [])
        print(f"allowed stake {ax}: used by {len(users)} theorem(s){': ' + ', '.join(sorted(users)) if users else ''}")
        print(f"    reason: {reason}")
    if problems:
        print("\nAXIOM AUDIT FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\naxiom audit passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
