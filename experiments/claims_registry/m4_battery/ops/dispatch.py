#!/usr/bin/env python3
"""Dispatch a Market 4 run only after every check that has ever stopped one for a reason that was not the agent.

  python3 dispatch.py --ref m4-workflow-v10 --engine <40-hex> --harness <40-hex> \
      --cases-url <url> --cases-sha256 <hex> [--constraints-url <url> --constraints-sha256 <hex>] \
      [--case-filter "a b c"] [--mock] [--prestep] [--lanes pool:5] [--lane-width 4] [--min-key 40] \
      [--set name=value ...] [--agent-clone ~/CIRISAgent-m4h4] [--preflight-only] [--no-wait]

Each preflight check names the run it comes from. Nothing is dispatched unless all pass.

  P1 workflow    the workflow file at --ref parses, has at most 25 inputs (GitHub's limit; the 26th made the file
                 unparseable, 2026-12-09) and defines every input this dispatch sends
  P2 cases       the cases file at --cases-url has --cases-sha256 (run 48142186136 stopped on a missing digest), and
                 every id in --case-filter is in it (run 48363179897 asked for oc-01)
  P3 constraints the constraints file has its sha256
  P4 pin         the harness commit is pushed and is byte-identical to the engine commit under the engine paths
                 (run 48322527856 was dispatched with a harness that was not rebased)
  P5 key         live runs: what is left on the key covers the floor plus the run's estimated cost (run 48356136830
                 stopped at the floor; costs measured from the reasoning streams: $0.165 an episode, $0.085 a
                 pre-step case)
  P6 load        no other live Market 4 run is spending from the same key, and at most 24 agents run at once
  P7 api         the GitHub API budget of this account is not nearly spent (`gh run watch` spent all 5,000 calls of
                 an hour on 2026-12-09; this script polls once every 3 minutes)

After the dispatch it finds the run, checks the plan job's manifest against what was sent, waits, and on a failure
prints which cases have no verdict and the command that reruns exactly those.
"""
import argparse, hashlib, json, os, re, subprocess, sys, time, urllib.request
import datetime as dt

import yaml

REPO = "CIRISAI/RATCHET"
WF = "market4_correction_eval.yml"
ENGINE_PATHS = ["ciris_engine", "ciris_adapters", "main.py", "requirements.txt"]
COST = {"run": 0.165, "prestep": 0.085}     # dollars per episode, measured (runs 48337584436, 48177988981)
ROOT = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True,
                               cwd=os.path.dirname(os.path.abspath(__file__))).strip()


def sh(*a, cwd=None, check=True):
    r = subprocess.run(list(a), capture_output=True, text=True, cwd=cwd)
    if check and r.returncode:
        raise SystemExit(f"command failed: {' '.join(a)}\n{r.stderr.strip()[:600]}")
    return r


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "m4-dispatch"}), timeout=120).read()


def key_remaining():
    k = open(os.path.expanduser("~/.openrouter_key")).read().strip()
    d = json.load(urllib.request.urlopen(urllib.request.Request(
        "https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + k}), timeout=30))["data"]
    return d.get("limit_remaining"), d.get("limit"), d.get("limit_reset")


def preflight(a, inputs):
    bad, notes = [], []
    # P1
    sh("git", "fetch", "-q", "origin", "--tags", cwd=ROOT)
    ref = a.ref if sh("git", "rev-parse", "-q", "--verify", a.ref + "^{commit}", cwd=ROOT, check=False).returncode == 0 else "origin/" + a.ref
    wf = sh("git", "show", f"{ref}:.github/workflows/{WF}", cwd=ROOT).stdout
    try:
        doc = yaml.safe_load(wf)
        defined = doc[True]["workflow_dispatch"]["inputs"]
    except Exception as e:  # noqa: BLE001
        return [f"P1 the workflow at {a.ref} does not parse: {e}"], notes
    if len(defined) > 25:
        bad.append(f"P1 the workflow at {a.ref} defines {len(defined)} inputs; GitHub allows 25")
    unknown = sorted(set(inputs) - set(defined))
    if unknown:
        bad.append(f"P1 the workflow at {a.ref} has no input named: {' '.join(unknown)}")
    missing = sorted(k for k, v in defined.items() if v.get("required") and "default" not in v and k not in inputs)
    if missing:
        bad.append(f"P1 required inputs not sent: {' '.join(missing)}")
    m = re.fullmatch(r"(pool:)?(\d+)", inputs["lanes"])
    if not m:
        bad.append(f"P1 lanes must be <n> or pool:<n>, got {inputs['lanes']}")
    elif m.group(1) and "pool:" not in wf:
        bad.append(f"P1 the workflow at {a.ref} has no shared pool (lanes=pool:<n> needs m4-workflow-v10 or later)")
    if not a.mock and not re.fullmatch(r"m4-workflow-v\d+", a.ref):
        notes.append(f"P1 note: a live run on {a.ref}, not on a workflow tag; a filed run must name a tag")
    # P2
    ids = []
    try:
        raw = fetch(a.cases_url)
        got = hashlib.sha256(raw).hexdigest()
        if got != a.cases_sha256:
            bad.append(f"P2 cases sha256 is {got}, not {a.cases_sha256}")
        ids = [json.loads(l)["case_id"] for l in raw.decode().splitlines() if l.strip()]
        unk = [c for c in a.case_filter.split() if c not in ids]
        if unk:
            bad.append(f"P2 case_filter names ids the cases file does not hold: {' '.join(unk)}")
    except Exception as e:  # noqa: BLE001
        bad.append(f"P2 could not read the cases file: {e}")
    n = (len(a.case_filter.split()) or len(ids)) * int(inputs.get("repeats", "1") or 1)
    # P3
    if a.constraints_url:
        try:
            got = hashlib.sha256(fetch(a.constraints_url)).hexdigest()
            if got != a.constraints_sha256:
                bad.append(f"P3 constraints sha256 is {got}, not {a.constraints_sha256}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"P3 could not read the constraints file: {e}")
    elif not a.mock and not a.prestep:
        notes.append("P3 note: a live run with no constraints file (packages are not pinned)")
    # P4
    clone = os.path.expanduser(a.agent_clone)
    for name, c in (("engine", a.engine), ("harness", a.harness)):
        if not re.fullmatch(r"[0-9a-f]{40}", c):
            bad.append(f"P4 --{name} must be a full 40-hex commit, got {c}")
    if not any(b.startswith("P4") for b in bad):
        sh("git", "fetch", "-q", "origin", "--tags", cwd=clone)
        for name, c in (("engine", a.engine), ("harness", a.harness)):
            if sh("git", "cat-file", "-e", c + "^{commit}", cwd=clone, check=False).returncode:
                bad.append(f"P4 the {name} commit {c[:12]} is not in {clone}")
            elif not sh("git", "branch", "-r", "--contains", c, cwd=clone).stdout.strip() \
                    and not sh("git", "tag", "--contains", c, cwd=clone).stdout.strip():
                bad.append(f"P4 the {name} commit {c[:12]} is not on any pushed branch or tag")
        if not any(b.startswith("P4") for b in bad):
            d = sh("git", "diff", "--stat", a.engine, a.harness, "--", *ENGINE_PATHS, cwd=clone).stdout.strip()
            if d:
                bad.append(f"P4 the harness differs from the engine under the engine paths (rebase it):\n{d}")
    # P5
    if not a.mock:
        try:
            left, limit, reset = key_remaining()
            est = n * COST["prestep" if a.prestep else "run"]
            floor = float(inputs["min_key_remaining_usd"])
            notes.append(f"P5 key: ${left:.2f} left of ${limit} ({reset}); this run: {n} episodes, about ${est:.2f}; floor ${floor:.0f}")
            if left < floor + 1.3 * est:
                bad.append(f"P5 the key has ${left:.2f} left; the floor (${floor:.0f}) plus 1.3 x the estimate (${est:.2f}) "
                           f"needs ${floor + 1.3 * est:.2f}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"P5 could not read the key's limit: {e}")
    # P6
    if m:
        agents = int(m.group(2)) * int(inputs["lane_width"])
        if agents > 24:
            bad.append(f"P6 {agents} agents at once; 24 drew provider refusals (keep lanes x lane_width at 24 or under)")
    if not a.mock and not a.allow_concurrent:
        live = json.loads(sh("gh", "run", "list", "-R", REPO, "--workflow", WF, "--status", "in_progress", "-L", "10",
                             "--json", "databaseId,displayTitle").stdout or "[]")
        if live:
            bad.append("P6 another Market 4 run is in progress (" + ", ".join(str(r["databaseId"]) for r in live) +
                       "); a mock one is harmless, a live one shares the key's in-flight budget. Pass --allow-concurrent to go on")
    # P7
    core = json.loads(sh("gh", "api", "rate_limit").stdout)["resources"]["core"]
    if core["remaining"] < 300:
        bad.append(f"P7 only {core['remaining']} GitHub API calls left this hour (resets "
                   f"{dt.datetime.fromtimestamp(core['reset'], dt.timezone.utc):%H:%MZ})")
    return bad, notes


def view(run, fields):
    for _ in range(5):
        r = sh("gh", "run", "view", str(run), "-R", REPO, "--json", fields, check=False)
        if r.returncode == 0:
            return json.loads(r.stdout)
        time.sleep(60)   # rate limit or a network blip: wait, do not die
    raise SystemExit(f"could not read run {run}: {r.stderr.strip()[:300]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True); ap.add_argument("--engine", required=True); ap.add_argument("--harness", required=True)
    ap.add_argument("--cases-url", required=True); ap.add_argument("--cases-sha256", required=True)
    ap.add_argument("--constraints-url", default=""); ap.add_argument("--constraints-sha256", default="")
    ap.add_argument("--case-filter", default=""); ap.add_argument("--mock", action="store_true"); ap.add_argument("--prestep", action="store_true")
    ap.add_argument("--lanes", default="1"); ap.add_argument("--lane-width", default="2"); ap.add_argument("--min-key", default="40")
    ap.add_argument("--set", action="append", default=[], help="any other workflow input, name=value")
    ap.add_argument("--agent-clone", default="~/CIRISAgent-m4h4"); ap.add_argument("--allow-concurrent", action="store_true")
    ap.add_argument("--preflight-only", action="store_true"); ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args()
    inputs = {"cases_url": a.cases_url, "cases_sha256": a.cases_sha256, "harness_ref": a.harness, "engine_commit": a.engine,
              "mock_llm": "true" if a.mock else "false", "prestep": "true" if a.prestep else "false",
              "lanes": a.lanes, "lane_width": a.lane_width, "repeats": "1", "amendment_field": "amendment_text",
              "traces": "true", "tool_rules": "false", "min_key_remaining_usd": a.min_key,
              "provider_order": "DeepInfra,Parasail", "llm_seed": "20261022"}
    if a.case_filter:
        inputs["case_filter"] = a.case_filter
    if a.constraints_url:
        inputs.update(constraints_url=a.constraints_url, constraints_sha256=a.constraints_sha256)
    for kv in a.set:
        k, _, v = kv.partition("="); inputs[k] = v
    bad, notes = preflight(a, inputs)
    for n in notes:
        print(n)
    if bad:
        print("\nNOT DISPATCHED:"); [print("  " + b) for b in bad]
        return 1
    print("preflight: all checks pass")
    if a.preflight_only:
        return 0
    t0 = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=5)
    sh("gh", "workflow", "run", WF, "-R", REPO, "--ref", a.ref, *[x for k, v in inputs.items() for x in ("-f", f"{k}={v}")])
    run = None
    for _ in range(12):
        time.sleep(10)
        rows = json.loads(sh("gh", "run", "list", "-R", REPO, "--workflow", WF, "--event", "workflow_dispatch", "-L", "5",
                             "--json", "databaseId,createdAt,headBranch").stdout)
        rows = [r for r in rows if dt.datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) >= t0 and r["headBranch"] == a.ref]
        if rows:
            run = min(rows, key=lambda r: r["createdAt"])["databaseId"]; break
    if run is None:
        raise SystemExit("dispatched, but the run did not appear in two minutes; look at the Actions page")
    print(f"run {run}: https://github.com/{REPO}/actions/runs/{run}", flush=True)
    if a.no_wait:
        return 0
    checked = False
    while True:
        v = view(run, "status,conclusion,jobs")
        plan = next((j for j in v["jobs"] if j["name"].startswith("Plan")), None)
        if plan and plan["conclusion"] == "success" and not checked:
            d = f"/tmp/m4-dispatch-{run}"
            sh("gh", "run", "download", str(run), "-R", REPO, "-n", "m4-frozen-cases", "-D", d)
            man = json.load(open(f"{d}/run-manifest.json"))
            diff = {k: (man.get(k), v2) for k, v2 in inputs.items() if k not in ("harness_ref",) and k in man and str(man.get(k)) != v2}
            if man.get("harness_commit") != a.harness:
                diff["harness_commit"] = (man.get("harness_commit"), a.harness)
            print("manifest: " + ("matches what was sent" if not diff else f"DIFFERS from what was sent: {diff}"),
                  "| key at start:", (man.get("key_preflight") or {}).get("limit_remaining"), flush=True)
            checked = True
        if v["status"] == "completed":
            break
        time.sleep(180)
    print(f"run {run}: {v['conclusion']}")
    red = [j for j in v["jobs"] if j["conclusion"] not in ("success", "skipped")]
    for j in red:
        log = sh("gh", "run", "view", str(run), "-R", REPO, "--log-failed", check=False).stdout
        errs = [l.split("##[error]", 1)[1].strip() for l in log.splitlines() if "##[error]" in l and "[36;1m" not in l]
        print(f"  {j['name']}: {j['conclusion']}"); [print("     " + e[:300]) for e in dict.fromkeys(errs) if "exit code" not in e][:12]
        break
    return 0 if v["conclusion"] == "success" else 2


if __name__ == "__main__":
    sys.exit(main())
