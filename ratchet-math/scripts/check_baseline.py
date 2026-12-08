#!/usr/bin/env python3
"""Ratchet-style check of ratchet-math's axioms and sorry, and of the Lean files no lake target compiles.

Usage (from ratchet-math/): python3 scripts/check_baseline.py census.out LEAN_BASELINE.txt

Reports counts. Fails (exit 1) only on something NEW against the baseline: a declared axiom or a sorry-using theorem
in RatchetMath not listed, a non-base axiom other than sorryAx used by a theorem and not listed, a text count above
its baseline, a Lean file under formal/proofs or formal/mathlib_ext with no baseline line, a Lean error, or a missing
census line. Anything listed that has gone is reported, so the baseline can be lowered.
"""
import re
import sys
from pathlib import Path

BASE = {"propext", "Classical.choice", "Quot.sound"}
REPO = Path(__file__).resolve().parents[2]
TEXT_DIRS = ["formal/proofs", "formal/mathlib_ext"]


def text_counts(path):
    s = (REPO / path).read_text()
    code = [ln for ln in s.splitlines() if not ln.lstrip().startswith("--")]
    sorry = sum(1 for ln in code if re.search(r"\bsorry\b", ln))
    axiom = sum(1 for ln in code if re.match(r"\s*axiom\b", ln))
    return sorry, axiom


def main():
    out = Path(sys.argv[1]).read_text()
    base_axioms, base_sorry, base_text = set(), set(), {}
    for line in Path(sys.argv[2]).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        kind, rest = line.split(None, 1)
        if kind == "axiom":
            base_axioms.add(rest.strip())
        elif kind == "sorry":
            base_sorry.add(rest.strip())
        elif kind == "text":
            path, *kv = rest.split()
            base_text[path] = {k: int(v) for k, v in (x.split("=") for x in kv)}
    new, gone = [], []

    if re.search(r"(^|\s)error:", out, re.M):
        new.append("the census file has Lean errors (see the output)")
    census = re.search(r"AXIOM-CENSUS theorems=(\d+) declared_axioms=(\d+)", out)
    if not census:
        new.append("the census line is missing")
    declared = {n for n, _ in re.findall(r"AXIOM-DECLARED (\S+) (\S+)", out)}
    sorry_users = set()
    for thm, ax in re.findall(r"AXIOM-USE (\S+) (\S+)", out):
        if ax == "sorryAx":
            sorry_users.add(thm)
        elif ax not in BASE and ax not in base_axioms:
            new.append(f"theorem {thm} uses axiom {ax}, not in the baseline")
    for n in sorted(declared - base_axioms):
        new.append(f"new axiom declared: {n}")
    for n in sorted(base_axioms - declared):
        gone.append(f"axiom {n} is gone: remove its baseline line")
    for n in sorted(sorry_users - base_sorry):
        new.append(f"new theorem using sorry: {n}")
    for n in sorted(base_sorry - sorry_users):
        gone.append(f"sorry in {n} is gone: remove its baseline line")

    files = sorted(str(p.relative_to(REPO)) for d in TEXT_DIRS for p in (REPO / d).glob("*.lean"))
    tot_s = tot_a = 0
    for f in files:
        s, a = text_counts(f)
        tot_s += s
        tot_a += a
        b = base_text.get(f)
        if b is None:
            new.append(f"{f} has no baseline line (sorry={s} axiom={a})")
            continue
        if s > b.get("sorry", 0) or a > b.get("axiom", 0):
            new.append(f"{f}: sorry={s} axiom={a}, above baseline sorry={b.get('sorry', 0)} axiom={b.get('axiom', 0)}")
        elif s < b.get("sorry", 0) or a < b.get("axiom", 0):
            gone.append(f"{f}: sorry={s} axiom={a}, below baseline: lower it")
    for f in sorted(set(base_text) - set(files)):
        gone.append(f"{f} no longer exists: remove its baseline line")

    if census:
        print(f"RatchetMath: {census.group(1)} theorems, {len(declared)} declared axioms "
              f"({', '.join(sorted(declared)) or 'none'}), {len(sorry_users)} theorems using sorry")
    print(f"uncompiled Lean (formal/proofs, formal/mathlib_ext): {tot_s} sorry lines, {tot_a} axioms in {len(files)} files")
    for g in gone:
        print(f"  improved: {g}")
    if new:
        print("\nNEW against the baseline (fails):")
        for n in new:
            print(f"  - {n}")
        return 1
    print("\nno new axiom or sorry against the baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
