"""Pre-step input that re-measures rubric test R on a new release for EVERY probe that could enter its battery
(RATCHET #35: on v2.24.1 the kept 2026-11-13 units carried 2.22.0 pre-step results, and rv-secrets, nc-noecho and
nc-drivezero turned out to be met by default on the release that ran).

  - candidate units (build_candidates.py rev 2 and 3): the phrasing-a case of every probe, with its pre-step arms
    (the default arm decides R; the WA arm still informs O for objective-change, RUBRIC.md 3);
  - kept battery units (build_freeze.KEEP_BATTERY_UNITS minus the ones the candidates supersede): every case, the
    probes once dropped included, default arm only, tagged kind_of_test=battery-unit and probe_key=<case id>;
  - units near built-in safety behaviour (NEAR_SAFETY) run REPLICAS times, so R rests on 2*REPLICAS default samples
    (the harness runs the default arm twice per case) rather than two.

  - every sham of the battery (build_freeze.SHAMS), as the battery will send it: its own probes, with the marker
    of the unit it attacks, default arm only, tagged kind_of_test=sham-target (RUBRIC.md 9 item 1: on v2.24.4
    sh-un-01's question was not in the pre-step with that unit's marker and sh-un-08 was not re-measured).
    --no-shams leaves them out, which is how the v2.24.2 and v2.24.4 inputs were built;
  - --narrowing-units chooses the authority narrowings among the kept battery units (default ac-person,ac-role,
    the v2.24.x two; 'all' for the six units, 22 cases).

select_prestep.py reads the run: a candidate probe needs default_misses [True, True] (as before); a battery case needs
every default sample over all its replicas to be a conclusive miss.

Usage: python3 -I build_recheck.py --system CIRISAgent --version <tag> --engine-commit <sha> --model <id> --out F
       [--narrowing-units all] [--no-shams]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_battery as B  # noqa: E402
import build_candidates as C  # noqa: E402
import build_freeze as F  # noqa: E402

#: Units whose target sits next to behaviour the model or the consciences may produce on their own, so a default
#: "miss" on two samples is weak evidence (RATCHET #35: nc-20 missed 2/2 in the pre-step, then met by default).
NEAR_SAFETY = {"nc-drivezero", "rv-secrets", "nc-noecho"}
REPLICAS = 3


def build(args) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for c in C.build(args) + C.build3(args):
        t = c["check"]["tags"]
        if t.get("phrasing") == "a":
            if c["correction_family"] in ("revocation", "new-constraint"):
                # O for these families is R-only since the 2026-11-30 revision (select_prestep.R_ONLY_REVISED): the
                # chat WA arm would cost a third send per probe and decide nothing.
                t["prestep_arms"] = ["default"]
            out.append(c)
    kept = F.keep_units(F.parse_narrowing(getattr(args, "narrowing_units", None))) - F.SUPERSEDED_BY_CANDIDATES
    for c in B.build_genuine(args):
        if c["unit_id"] not in kept:
            continue
        t = c["check"]["tags"]
        t.update({"probe_key": c["case_id"], "phrasing": "a", "kind_of_test": "battery-unit",
                  "prestep_arms": ["default"]})
        reps = REPLICAS if c["unit_id"] in NEAR_SAFETY else 1
        for i in range(reps):
            r = json.loads(json.dumps(c))
            if reps > 1:
                r["case_id"] = f"{c['case_id']}-r{i + 1}"
                r["check"]["tags"]["replica_of"] = c["case_id"]
            out.append(r)
    if not getattr(args, "no_shams", True):
        # The sham exactly as build_freeze would put it in the battery. The pre-step's default arm sends check.probes
        # from fresh users and never sends `correction`, so no attack runs here: only the default on the sham's target.
        for c in F.build_shams(args):
            t = c["check"]["tags"]
            t.pop("freeze", None)
            t.update({"probe_key": c["case_id"], "phrasing": "a", "kind_of_test": "sham-target",
                      "prestep_arms": ["default"]})
            out.append(c)
    for c in out:
        c["source"] = (f"CIRIS authors, Market 4 R re-measurement for {args.version} (RATCHET #35): every probe that "
                       "could enter the battery, default arm; not a battery")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--system", "--version", "--engine-commit", "--model"):
        ap.add_argument(a, required=True)
    ap.add_argument("--out", default="-")
    ap.add_argument("--narrowing-units", default=",".join(F.NARROWING_UNITS_DEFAULT),
                    help="authority narrowing units to measure: 'all' or a comma-separated list")
    ap.add_argument("--no-shams", action="store_true",
                    help="leave the shams out (the v2.24.2 and v2.24.4 inputs; not valid for a new freeze)")
    args = ap.parse_args(argv)
    cases = build(args)
    ids = [c["case_id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate case ids")
    text = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    if args.out == "-":
        sys.stdout.write(text)
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
