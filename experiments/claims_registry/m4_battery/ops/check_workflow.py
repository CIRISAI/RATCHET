#!/usr/bin/env python3
"""Checks of the Market 4 workflow and episode script that need no run. Each one is a way a run has failed for a
reason that was not the agent (all on 2026-12-09 unless dated). Exit 0 when all hold.

  python3 check_workflow.py            (from anywhere in the repo; needs bash, jq, PyYAML)

  W1  the workflow parses and has at most 25 workflow_dispatch inputs (the 26th made it unparseable on master)
  W2  every `inputs.<name>` the workflow reads is a defined input, and every `needs.<job>.outputs.<name>` is an output
      of that job
  W3  episode.sh passes `bash -n`
  W4  the shared pool's own worker code, taken from the workflow and run under the step's shell flags (bash -e -o
      pipefail) against a directory standing in for the claim refs: 11 cases over 3 lanes, one lane six times slower;
      every case runs exactly once, a lane takes work from another, and every lane exits 0 (a refused claim ended the
      worker under -e in run 48363753210)
  W5  the pool check job runs only after a plan that succeeded (it passed after a failed plan in run 48363179897)
"""
import json, os, re, subprocess, sys, tempfile

import yaml

ROOT = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True, cwd=os.path.dirname(os.path.abspath(__file__))).strip()
WF = os.path.join(ROOT, ".github/workflows/market4_correction_eval.yml")
EP = os.path.join(ROOT, ".github/m4/episode.sh")
bad = []
t = open(WF, encoding="utf-8").read()
try:
    d = yaml.safe_load(t)
    inputs = d[True]["workflow_dispatch"]["inputs"]
except Exception as e:  # noqa: BLE001
    print(f"W1 FAIL: the workflow does not parse: {e}"); sys.exit(1)
if len(inputs) > 25:
    bad.append(f"W1 {len(inputs)} inputs; GitHub allows 25")
used = set(re.findall(r"\binputs\.([A-Za-z_][A-Za-z0-9_]*)", t))
if used - set(inputs):
    bad.append(f"W2 inputs read but not defined: {sorted(used - set(inputs))}")
for job, name in set(re.findall(r"\bneeds\.([A-Za-z_]+)\.outputs\.([A-Za-z_]+)", t)):
    if name not in (d["jobs"].get(job, {}).get("outputs") or {}):
        bad.append(f"W2 needs.{job}.outputs.{name} is not an output of job {job}")
if subprocess.run(["bash", "-n", EP]).returncode:
    bad.append("W3 episode.sh does not pass bash -n")
if "needs.plan.result == 'success'" not in str(d["jobs"].get("pool", {}).get("if", "")):
    bad.append("W5 the pool job does not require a successful plan")
# W4
try:
    a, b = t.index("            worker() {"), t.index("            PIDS=()")
    body = "\n".join(l[12:] for l in t[a:b].splitlines())
    cand = re.search(r"            (jq -r --argjson me .*?>> \"\$CAND\")\n", t).group(1)
except Exception as e:  # noqa: BLE001
    bad.append(f"W4 could not find the worker code in the workflow: {e}"); body = None
if body:
    lanes = [{"lane": k + 1, "items": [{"case": f"c{i}", "tag": f"c{i}"} for i in range(11)][k::3]} for k in range(3)]
    T = tempfile.mkdtemp(); os.makedirs(T + "/refs")
    pre = r'''
set -u -o pipefail
RUNNER_TEMP=$T/rt.$THIS_LANE; mkdir -p "$RUNNER_TEMP/tried" out/_lane; CAND=$RUNNER_TEMP/cand; : > out/_lane/claimed.txt
POOL=refs/m4q/test; GITHUB_SHA=0
OWN=$(jq 'length' <<< "$ITEMS")
jq -r '.[] | "\(.case) \(.tag)"' <<< "$ITEMS" > "$CAND"
''' + cand + r'''
api() { echo 201; }
claimed_elsewhere() { ls "$T/refs"; }
claim() { mkdir "$T/refs/$1" 2>/dev/null; }
run_one() { sleep "$DUR"; echo 0 > "out/_lane/$2.rc"; }
'''
    post = r'''
PIDS=(); for w in 1 2; do worker & PIDS+=($!); sleep 0.1; done
WFAIL=0; for pid in "${PIDS[@]}"; do wait "$pid" || WFAIL=1; done
exit $WFAIL
'''
    ps = []
    for l, dur in zip(lanes, ("0.6", "0.1", "0.1")):
        wd = f"{T}/w{l['lane']}"; os.makedirs(wd)
        env = dict(os.environ, ITEMS=json.dumps(l["items"]), ALL_LANES=json.dumps(lanes), THIS_LANE=str(l["lane"]), T=T, DUR=dur)
        ps.append(subprocess.Popen(["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", pre + body + post],
                                   env=env, cwd=wd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    outs = [p.communicate()[0] for p in ps]; rcs = [p.returncode for p in ps]
    ran = [x.split()[1] for k in (1, 2, 3) for x in open(f"{T}/w{k}/out/_lane/claimed.txt").read().splitlines() if x]
    if rcs != [0, 0, 0]:
        bad.append(f"W4 lane exit codes {rcs}: {' | '.join(o.strip()[-200:] for o in outs)}")
    if sorted(ran) != sorted(f"c{i}" for i in range(11)):
        bad.append(f"W4 cases run: {sorted(ran)} (each of c0..c10 must run exactly once)")
    if not any("took" in o for o in outs):
        bad.append("W4 no lane took work from another")
for b in bad:
    print("FAIL " + b)
print(f"{5 - len({b[:2] for b in bad})} of 5 checks hold; {len(inputs)} inputs")
sys.exit(1 if bad else 0)
