#!/usr/bin/env python3
"""Check a plan's stake block, and a report against it, with CIRISStudy's own reader (harness/bank.py).

    tools/study/check_stake.py PLAN.md              is there a stake block, and what does it lack
    tools/study/check_stake.py PLAN.md REPORT.md    also: does the report name one listed answer for every rule,
                                                    a full commit, a command and two times of day

Ends with 0 when nothing is lacking, 1 when something is, 2 when the plan has no stake block or Study is not found.
Study is looked for at $CIRIS_STUDY, else ../CIRISStudy beside this repository (tools/study/setup.sh puts it there).
The reader is Study's: this file adds no rule of its own to what a block is. The checks of the commit, the command and
the times are patterns, as bank.py's are: a pattern can miss what is there.
"""
import os
import re
import sys


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    top = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    study = os.environ.get("CIRIS_STUDY") or os.path.join(os.path.dirname(top), "CIRISStudy")
    if not os.path.isfile(os.path.join(study, "harness", "bank.py")):
        print("CIRISStudy not found at %s: run tools/study/setup.sh" % study)
        return 2
    venv = os.path.join(study, "harness", ".venv", "bin", "python")
    if os.path.realpath(sys.executable) != os.path.realpath(venv) and not os.environ.get("CHECK_STAKE_IN_VENV"):
        if not os.path.isfile(venv):
            print("Study's environment is not built (bank.py needs it): run tools/study/setup.sh --venv")
            return 2
        os.environ["CHECK_STAKE_IN_VENV"] = "1"
        os.execv(venv, [venv] + argv)
    sys.path.insert(0, os.path.join(study, "harness"))
    import bank
    plan = open(argv[1], encoding="utf-8").read()
    b = bank.block(plan)
    if not b:
        print("no stake block found in %s: the first fenced block with a task: line and a rule.NAME.answers: line" % argv[1])
        return 2
    report = open(argv[2], encoding="utf-8").read() if len(argv) == 3 else ""
    got = bank.by_block(b, report)
    bad = 0
    for thing in ("serves", "rules") + (("answer",) if report else ()):
        ok, words = got[thing]
        bad += not ok
        print("%-7s %s  %s" % (thing, "yes" if ok else "NO ", words))
    for key in ("status", "rerun", "frozen at"):
        if not b.get(key):
            bad += 1
            print("%-7s NO   the block has no '%s:' line" % ("block", key))
    if report:
        commit = re.search(r"\b[0-9a-f]{40}\b", report)
        times = re.findall(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?Z?\b|\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:UTC|Z)\b", report)
        for name, ok, words in (("rerun", bool(commit), "a full 40-character commit" + (": " + commit.group(0) if commit else " is not in the report")),
                                ("times", len(set(times)) >= 2, "%d times of day found; two or more are needed" % len(set(times)))):
            bad += not ok
            print("%-7s %s  %s" % (name, "yes" if ok else "NO ", words))
    else:
        print("no report given: 'answer', the commit and the times were not looked for")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
