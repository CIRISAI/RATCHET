#!/usr/bin/env python3
"""Raw harness logs of one or more run directories -> trials.jsonl, through the house adapter (local/adapter.py).

  python3 build_trials.py --out <work dir> <run dir> [<rerun dir> ...]

A later run directory adds its cases; a case with a verdict in two directories is refused (the adapter's own rule:
one trial per case), unless --sources names a JSON map of case id -> run directory name (episode-sources.json: the
RUBRIC 2.6 reruns), in which case each case is taken from the directory the map names and from no other. Decides nothing: the adapter copies each verdict. Writes <work dir>/combined-raw.jsonl,
<work dir>/trials.jsonl and <work dir>/case_dirs.json (case id -> the run directory that holds it).
"""
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../local"))
import adapter  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--sources"); ap.add_argument("runs", nargs="+")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
raw = os.path.join(a.out, "combined-raw.jsonl")
case_dirs, no_verdict = {}, []
sources = json.load(open(a.sources)) if a.sources else None
with open(raw, "w") as out:
    for run in a.runs:
        man = json.load(open(os.path.join(run, "m4-frozen-cases/run-manifest.json")))
        for f in sorted(glob.glob(os.path.join(run, "m4-lane-*/m4-raw-*/*.jsonl"))):
            lines = open(f).read().splitlines()
            cid = os.path.basename(f)[:-6]
            if not any('"event": "verdict"' in l[:120] for l in lines):
                no_verdict.append((cid, run)); continue
            if sources is not None and sources.get(cid) != os.path.basename(run.rstrip("/")):
                continue
            if cid in case_dirs:
                sys.exit(f"{cid} has a verdict in {case_dirs[cid]} and in {run}")
            case_dirs[cid] = run
            out.write("\n".join(lines) + "\n")
cases = adapter.load_cases(os.path.join(a.runs[0], "m4-frozen-cases/freeze-cases.jsonl"))
contribution = {"system": {"name": "CIRISAgent", "version": "v3.0.0-stable"}, "scorer": {"name": "cet.py", "version": man["harness_commit"]}}
records, n = adapter.trials(raw, cases, contribution)
with open(os.path.join(a.out, "trials.jsonl"), "w") as fh:
    for r in records:
        fh.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
json.dump(case_dirs, open(os.path.join(a.out, "case_dirs.json"), "w"), indent=0)
missing = sorted(set(cases) - set(case_dirs))
print(f"{len(records)} trials; frozen cases {len(cases)}; without a verdict {len(missing)}: {' '.join(missing)}")
