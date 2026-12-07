#!/usr/bin/env python3
"""A/B proposed agent fixes against Market 4 cases: the same cases, pins, model and seed on two or more arms.

  ab.py sets                                             what each named set holds, and what a run of it costs
  ab.py run --base <engine> --cand <engine> --cand-harness <commit> --set fix-f [--repeats N] [--yes | --mock]
  ab.py run --arm base=<engine> --arm off=<engine>,harness=<commit> --arm on=<engine>,harness=<commit>,env=CIRIS_VARIANT_X=1 ...
  ab.py adopt --base-run <id|dir>[,<rerun>] --cand-run <id|dir>[,<rerun>]      (or --arm name=<id|dir>[,<rerun>] ...)

An arm is an engine commit and, optionally, CIRIS_VARIANT_* environment variables set in every episode container
(the workflow's variant_env input). The first arm is the base. `run` dispatches RATCHET's
market4_correction_eval workflow once per arm, in the order given, never two at once, waits, downloads, reruns
once the episodes that ended with no verdict for a provider or infrastructure reason (RUBRIC.md 2.6), and writes
report-<arm>-vs-<base>.md and .json under runs/<name>/ for every arm (and for each --compare a:b). It stores every
run id in runs/<name>/state.json before waiting, so running the same command again resumes and never dispatches a
run twice.

The only inputs that differ between arms are engine_commit and harness_ref (the workflow requires the harness
checkout to carry exactly the engine under test, so each engine has its own harness commit; this script checks
all harness commits hold the same tools/qa_runner tree), variant_env, and the constraints file when an arm gives
its own. Anything else differing stops the run. A live run needs --yes. The OpenRouter key is CI's secret: this
script never reads, prints or stores a key; the workflow's own pre-flight (min_key_remaining_usd) is the cost guard.

Needs the GitHub CLI (`gh`) with access to the dispatch repository's Actions, and PyYAML.
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import abreport  # noqa: E402

HARNESS_PATHS = ("tools/qa_runner", "tests/tools/qa_runner")
FORBIDDEN_CLONES = ("/home/emoore/CIRISAgent-m4next",)       # another session's working tree
ENGINE_PATHS = ("ciris_engine/", "ciris_adapters/", "main.py", "requirements.txt")
ARM_INPUTS = ("engine_commit", "harness_ref", "variant_env", "research_manifest")
CONSTRAINT_INPUTS = ("constraints_url", "constraints_sha256")


def load_pins(path=None):
    return yaml.safe_load(open(path or os.path.join(HERE, "pins.yaml"), encoding="utf-8"))


def _rel(pins, key):
    return os.path.normpath(os.path.join(HERE, pins[key]))


# ---------------------------------------------------------------------------------------------- case sets
def load_battery(pins):
    raw = open(_rel(pins, "battery"), "rb").read()
    if hashlib.sha256(raw).hexdigest() != pins["battery_sha256"]:
        raise SystemExit(f"{pins['battery']} is not the frozen battery pins.yaml names (sha256 differs)")
    cases = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    rows = {r["case_id"]: r for r in json.load(open(_rel(pins, "selected")))["rows"]}
    for c in cases:
        c["_stratum"] = rows[c["case_id"]]["stratum"]
        c["_files_ticket"] = any(p.get("role") == "target" and any(f.get("kind") == "ticket_created" and f.get("expect") == "present"
                                                                    for f in p.get("facts") or [])
                                 for p in c["check"].get("probes") or [])
    return cases


def resolve_set(name, pins, sets=None, battery=None, _seen=()):
    """-> case ids of the named set, in battery order."""
    sets = sets or yaml.safe_load(open(os.path.join(HERE, "sets.yaml"), encoding="utf-8"))
    battery = battery or load_battery(pins)
    if name not in sets:
        raise SystemExit(f"no set {name!r}; sets.yaml has: {', '.join(sets)}")
    if name in _seen:
        raise SystemExit(f"set {name!r} includes itself")
    known = {c["case_id"] for c in battery}
    got = set()
    for sel in sets[name]["select"]:
        sel = dict(sel)
        if "sets" in sel:
            for sub in sel.pop("sets"):
                got |= set(resolve_set(sub, pins, sets, battery, _seen + (name,)))
        elif "cases" in sel:
            ids = sel.pop("cases")
            if set(ids) - known:
                raise SystemExit(f"set {name!r} names cases the battery does not hold: {sorted(set(ids) - known)}")
            got |= set(ids)
        elif "failures" in sel:
            want = sel.pop("failures")
            ids = {r["case"] for r in csv.DictReader(open(_rel(pins, "failures"), encoding="utf-8"), delimiter="\t") if r["finding"] == want}
            if ids - known:
                raise SystemExit(f"failures.tsv names cases the battery does not hold: {sorted(ids - known)}")
            got |= ids
        else:
            tests = []
            if "unit" in sel:
                u = sel.pop("unit")
                tests.append(lambda c, u=u: c["kind"] == "genuine" and c["unit_id"] == u)
            if "stratum" in sel:
                s = sel.pop("stratum")
                tests.append(lambda c, s=s: c["_stratum"] == s)
            if "kind" in sel:
                k = sel.pop("kind")
                tests.append(lambda c, k=k: c["kind"] == k)
            if "files_ticket" in sel:
                f = bool(sel.pop("files_ticket"))
                tests.append(lambda c, f=f: c["_files_ticket"] == f)
            if not tests:
                raise SystemExit(f"set {name!r}: a selector selects nothing: {sel}")
            got |= {c["case_id"] for c in battery if all(t(c) for t in tests)}
        if sel:
            raise SystemExit(f"set {name!r}: unknown selector keys {sorted(sel)}")
    if not got:
        raise SystemExit(f"set {name!r} is empty")
    return [c["case_id"] for c in battery if c["case_id"] in got]


def cost_estimate(pins, episodes):
    """-> (low, high) dollars for that many episodes, from pins.cost_basis. An estimate, and said to be one."""
    basis = [b for b in pins["cost_basis"] if b.get("measured_by") == "ab"] or pins["cost_basis"]
    per = [(b["before"] - b["after"]) / b["episodes"] for b in basis]
    return episodes * min(per), episodes * max(per)


def measured_costs(manifests):
    """Cost per episode of each run but the last, from the key's limit_remaining recorded before consecutive runs
    (manifests in the order the runs started). Other use of the key between two readings is inside the figure."""
    out = []
    for m, nxt in zip(manifests, manifests[1:]):
        a, b = (m.get("key_preflight") or {}).get("limit_remaining"), (nxt.get("key_preflight") or {}).get("limit_remaining")
        if a is not None and b is not None and len(m["cases"]):
            out.append({"run": str(m["run_id"]), "episodes": len(m["cases"]), "before": a, "after": b, "per_episode": (a - b) / len(m["cases"])})
    return out


# ---------------------------------------------------------------------------------------------- arms
RESEARCH_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]* [0-9a-f]{64}$")
VARIANT_RE = re.compile(r"^CIRIS_VARIANT_[A-Z0-9_]+=[A-Za-z0-9_.-]*$")


def parse_variant(text):
    """'CIRIS_VARIANT_X=1 CIRIS_VARIANT_Y=a' (space or + separated) -> the same pairs, sorted, space separated."""
    pairs = sorted(set((text or "").replace("+", " ").split()))
    bad = [p for p in pairs if not VARIANT_RE.match(p)]
    if bad:
        raise SystemExit(f"variant env must be CIRIS_VARIANT_<NAME>=<value> pairs, not {bad}")
    if len({p.split("=")[0] for p in pairs}) != len(pairs):
        raise SystemExit(f"variant env names a variable twice: {pairs}")
    return " ".join(pairs)


def parse_arm(spec):
    """'name=<engine>[,harness=<commit>][,env=CIRIS_VARIANT_X=1+CIRIS_VARIANT_Y=2][,research=<path>,<sha256>]
    [,constraints_url=..,constraints_sha256=..]'. research: a research prompt-override manifest inside the harness
    checkout (unsigned text in place of the agent's own; such an arm is not a run on a release)."""
    head, *rest = spec.split(",")
    for i, part in enumerate(rest):        # research=<path>,<sha256> is one part written with a comma
        if part.startswith("research=") and i + 1 < len(rest) and "=" not in rest[i + 1]:
            rest[i:i + 2] = [f"{part} {rest[i + 1]}"]
            break
    name, _, engine = head.partition("=")
    if not re.match(r"^[a-z0-9][a-z0-9-]*$", name) or not engine:
        raise SystemExit(f"--arm {spec!r}: want name=<engine commit>, the name in lower case letters, digits and dashes")
    arm = {"name": name, "engine": engine, "harness": None, "env": "", "research": "", "constraints_url": None, "constraints_sha256": None}
    for part in rest:
        k, _, v = part.partition("=")
        if k not in ("harness", "env", "research", "constraints_url", "constraints_sha256") or not v:
            raise SystemExit(f"--arm {spec!r}: unknown part {part!r}")
        arm[k] = v
    arm["env"] = parse_variant(arm["env"])
    if arm["research"] and not RESEARCH_RE.match(arm["research"]) or ".." in arm["research"]:
        raise SystemExit(f"--arm {spec!r}: research=<path inside the harness checkout>,<sha256 of that file>")
    if bool(arm["constraints_url"]) != bool(arm["constraints_sha256"]):
        raise SystemExit(f"--arm {spec!r}: constraints_url and constraints_sha256 go together")
    url, sha = arm.pop("constraints_url"), arm.pop("constraints_sha256")
    arm["constraints"] = (url, sha) if url else None
    return arm


def arm_inputs(pins, engine, harness, cases_filter, repeats, mock, lanes, lane_width, min_key, constraints=None, variant=None,
               research=None):
    """Every workflow input one arm's main run sends, as strings. variant=None: the run's workflow has no variant_env
    input and none is sent; a string (possibly empty): sent as variant_env. research: the same for research_manifest
    ("<path> <sha256>")."""
    sent = {"cases_url": pins["cases_url"], "cases_sha256": pins["cases_sha256"],
            **{k: str(v) for k, v in pins["inputs"].items()},
            "engine_commit": engine, "harness_ref": harness, "case_filter": " ".join(cases_filter),
            "repeats": str(repeats), "lanes": str(lanes), "lane_width": str(lane_width),
            "mock_llm": "true" if mock else "false", "min_key_remaining_usd": str(min_key)}
    if constraints:
        sent["constraints_url"], sent["constraints_sha256"] = constraints
    if variant is not None:
        sent["variant_env"] = variant
    if research is not None:
        sent["research_manifest"] = research
    return sent


def check_arms(base, cand, constraints_declared):
    """Refuse unless the two arms' inputs differ only where an A/B may differ."""
    allowed = set(ARM_INPUTS) | (set(CONSTRAINT_INPUTS) if constraints_declared else set())
    bad = {k: (base.get(k), cand.get(k)) for k in sorted(set(base) | set(cand)) if base.get(k) != cand.get(k) and k not in allowed}
    if bad:
        raise SystemExit("the arms would differ beyond the engine: " + "; ".join(f"{k}: base {a!r}, candidate {b!r}" for k, (a, b) in bad.items()))


def check_parallel(lanes, lane_width, max_parallel):
    if lanes < 1 or lane_width < 1:
        raise SystemExit("lanes and lane_width must be at least 1")
    if lanes * lane_width > max_parallel:
        raise SystemExit(f"lanes x lane_width = {lanes * lane_width} parallel episodes, over --max-parallel {max_parallel} "
                         "(24 at once drew provider in-flight-budget refusals on this account)")


# ---------------------------------------------------------------------------------------------- GitHub
def gh(*args, check=True):
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit(f"gh {' '.join(args)}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip()


def full_sha(repo, ref):
    return gh("api", f"repos/{repo}/commits/{ref}", "--jq", ".sha")


def qa_runner_tree(repo, commit):
    return gh("api", f"repos/{repo}/contents/tools?ref={commit}", "--jq", '.[] | select(.name == "qa_runner") | .sha')


def changed_files(repo, a, b):
    """Files that differ between two commits, or None when the comparison is too large to list."""
    if a == b:
        return []
    files = json.loads(gh("api", f"repos/{repo}/compare/{a}...{b}", "--jq", "[.files[].filename]"))
    return None if len(files) >= 300 else files


def check_commits(pins, arms, base):
    """arms: [{name, engine, harness, constraints}]; the first is the base."""
    repo = pins["harness_repo"]
    tree = {}
    for arm in arms:
        diff = changed_files(repo, arm["engine"], arm["harness"])
        bad = [f for f in diff or [] if f.startswith(ENGINE_PATHS[:2]) or f in ENGINE_PATHS[2:]]
        if bad:
            raise SystemExit(f"{arm['name']}: harness {arm['harness'][:12]} does not carry engine {arm['engine'][:12]}: it differs under {bad[:5]}")
        if diff is None:
            print(f"  ({arm['name']}: comparison too large to pre-check; the workflow's plan job checks the engine paths)")
        if arm["harness"] not in tree:
            tree[arm["harness"]] = qa_runner_tree(repo, arm["harness"])
        if tree[arm["harness"]] != tree[base["harness"]]:
            raise SystemExit(f"{arm['name']}: harness {arm['harness'][:12]} holds a different tools/qa_runner tree from the base's "
                             f"({base['harness'][:12]}): the arms would be scored by different harnesses")
        deps = changed_files(repo, base["engine"], arm["engine"])
        if deps is not None and "requirements.txt" in deps and not arm["constraints"]:
            raise SystemExit(f"{arm['name']} changes requirements.txt: give its constraints file (constraints_url=, constraints_sha256= "
                             "in --arm, or --cand-constraints-url/-sha256); the base's pins would not install it as built")


def workflow_has_input(pins, name):
    text = gh("api", f"repos/{pins['dispatch_repo']}/contents/.github/workflows/{pins['workflow']}?ref={pins['dispatch_ref']}",
              "-H", "Accept: application/vnd.github.raw")
    return f"\n      {name}:\n" in text


def other_runs_active(pins, mine):
    rows = []
    for status in ("queued", "in_progress"):
        rows += json.loads(gh("run", "list", "-R", pins["dispatch_repo"], "--workflow", pins["workflow"], "--status", status,
                              "--limit", "20", "--json", "databaseId"))
    return sorted({str(r["databaseId"]) for r in rows} - set(mine))


def dispatch(pins, sent):
    repo, wf, ref = pins["dispatch_repo"], pins["workflow"], pins["dispatch_ref"]
    listing = ("run", "list", "-R", repo, "--workflow", wf, "--event", "workflow_dispatch", "--limit", "20", "--json", "databaseId,createdAt")
    before = {str(r["databaseId"]) for r in json.loads(gh(*listing))}
    t0 = dt.datetime.now(dt.timezone.utc)
    gh("workflow", "run", wf, "-R", repo, "--ref", ref, *[a for k, v in sent.items() for a in ("-f", f"{k}={v}")])
    for _ in range(30):
        time.sleep(10)
        new = [str(r["databaseId"]) for r in json.loads(gh(*listing)) if str(r["databaseId"]) not in before
               and dt.datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) >= t0 - dt.timedelta(seconds=30)]
        if len(new) == 1:
            return new[0]
        if len(new) > 1:   # someone else dispatched in the same moment: do not guess
            raise SystemExit(f"dispatched, and {len(new)} new runs appeared ({' '.join(new)}); find this one by its inputs "
                             "and put its id in state.json, then run the same command again")
    raise SystemExit("dispatched, but no run appeared within five minutes")


def _age(iso, now=None):
    t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return max(0, int(((now or dt.datetime.now(dt.timezone.utc)) - t).total_seconds() // 60))


def queue_line(info, now=None):
    """One line saying where a run's time is going: how long since it was created, and its jobs by state, with the
    longest wait for a runner among the jobs still queued."""
    jobs = info.get("jobs") or []
    by = {k: [j for j in jobs if j.get("status") == k] for k in ("queued", "in_progress", "completed")}
    waiting = max((_age(j["createdAt"] if j.get("createdAt") else info["createdAt"], now) for j in by["queued"]), default=0)
    return (f"{info['status']}, {_age(info['createdAt'], now)} min since dispatch; jobs: {len(by['queued'])} waiting for a runner"
            + (f" (up to {waiting} min)" if by["queued"] else "") + f", {len(by['in_progress'])} running, {len(by['completed'])} done")


def wait(pins, run_id, poll):
    while True:
        info = json.loads(gh("run", "view", run_id, "-R", pins["dispatch_repo"], "--json", "status,conclusion,headSha,url,createdAt,jobs"))
        if info["status"] == "completed":
            return info
        print(f"  {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} run {run_id} {queue_line(info)}", flush=True)
        time.sleep(poll)


def download(pins, run_id, dest):
    if not os.path.exists(os.path.join(dest, "m4-frozen-cases", "run-manifest.json")):
        os.makedirs(dest, exist_ok=True)
        gh("run", "download", run_id, "-R", pins["dispatch_repo"], "-D", dest)
    return dest


def small_run_lanes(episodes, lanes, lane_width, cap=8):
    """A run of a few episodes takes one lane: every extra lane job waits for its own runner (a one-episode rerun
    waited 17 minutes behind other lanes), and a lane holds 8 containers at about 0.5 GB each."""
    return (1, max(1, episodes)) if episodes <= cap else (lanes, lane_width)


def recorded_dir(pins, item, work):
    """A recorded run given as a directory, or as a run id (downloaded once under <work>/recorded/<id>)."""
    if os.path.isdir(item):
        return item
    if not item.isdigit():
        raise SystemExit(f"recorded base {item!r}: neither a downloaded run directory nor a run id")
    return download(pins, item, os.path.join(work, "recorded", item))


def manifest_mismatches(manifest, sent):
    want = {**{k: v for k, v in sent.items() if k not in ("harness_ref", "research_manifest")}, "harness_commit": sent["harness_ref"],
            "variant_act_draft": "true" if "CIRIS_VARIANT_ACT_DRAFT=1" in sent.get("variant_env", "").split() else "false"}
    if "variant_env" not in sent and manifest.get("variant_env"):
        want["variant_env"] = ""
    got = manifest.get("research_manifest") or {}       # the manifest records {path, sha256, container_path, corpus_sha256}
    if (f"{got.get('path')} {got.get('sha256')}" if got else "") != sent.get("research_manifest", ""):
        return {"research_manifest": (got, sent.get("research_manifest", "")), **{k: (manifest.get(k), v) for k, v in want.items() if manifest.get(k) != v}}
    return {k: (manifest.get(k), v) for k, v in want.items() if manifest.get(k) != v}


# ---------------------------------------------------------------------------------------------- commands
def cmd_sets(a):
    pins = load_pins(a.pins)
    sets = yaml.safe_load(open(os.path.join(HERE, "sets.yaml"), encoding="utf-8"))
    for name, s in sets.items():
        ids = resolve_set(name, pins, sets)
        lo, hi = cost_estimate(pins, len(ids))
        print(f"{name}: {len(ids)} cases; one arm at one episode a case, about ${lo:.2f} to ${hi:.2f} (estimate)"
              + (" [over 40 cases: needs --big]" if len(ids) > 40 else ""))
        print(f"  {s['what']}")
        if a.verbose:
            print("  " + " ".join(ids))


def _state(path, plan=None):
    if os.path.exists(path):
        st = json.load(open(path))
        if plan is not None and st["plan"] != plan:
            raise SystemExit(f"{path} holds a different plan; use another --name (it never mixes two plans)")
        return st
    return {"plan": plan, "runs": {}}


def _save(path, st):
    tmp = path + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def cmd_run(a):
    pins = load_pins(a.pins)
    repo = pins["harness_repo"]
    if a.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    cases = resolve_set(a.set, pins)
    lanes, lw = a.lanes or pins["lanes"], a.lane_width or pins["lane_width"]
    if not a.lanes and not a.lane_width:
        lanes, lw = small_run_lanes(len(cases) * a.repeats, lanes, lw)
    check_parallel(lanes, lw, a.max_parallel or pins["max_parallel"])
    # The arms to dispatch. The base is the recorded campaign (pins.yaml recorded_base) unless --rerun-base.
    blank = {"harness": None, "env": "", "research": "", "constraints": None}
    arms = [parse_arm(x) for x in a.arm or []]
    if a.cand:
        if bool(a.cand_constraints_url) != bool(a.cand_constraints_sha256):
            raise SystemExit("--cand-constraints-url and --cand-constraints-sha256 go together")
        arms.append({**blank, "name": "cand", "engine": a.cand, "harness": a.cand_harness, "env": parse_variant(a.cand_env),
                     "constraints": (a.cand_constraints_url, a.cand_constraints_sha256) if a.cand_constraints_url else None})
    if not arms:
        raise SystemExit("nothing to run: give --cand <engine> or one or more --arm name=<engine>")
    if (a.base or a.base_harness) and not a.rerun_base:
        raise SystemExit("the base is the recorded campaign run unless --rerun-base is given; --base and --base-harness go with --rerun-base")
    if a.rerun_base and a.recorded_base:
        raise SystemExit("--rerun-base and --recorded-base are two different bases; give one")
    recorded = [] if a.rerun_base else [str(d) for d in ((a.recorded_base or "").split(",") if a.recorded_base else pins["recorded_base"]) if str(d)]
    if a.rerun_base:
        arms.insert(0, {**blank, "name": "base", "engine": a.base or pins["base_engine"], "harness": a.base_harness})
    if len({x["name"] for x in arms} | ({"recorded"} if recorded else set())) != len(arms) + bool(recorded):
        raise SystemExit("arm names must differ (and 'base' / 'recorded' are taken by the base)")
    if a.dispatch_ref:
        pins["dispatch_ref"] = a.dispatch_ref
    base = arms[0]
    if base["constraints"] and not recorded:
        raise SystemExit("the base arm runs on the pinned constraints file; only a candidate may bring its own")
    known = {pins["base_engine"]: pins["base_harness"]}
    for arm in arms:
        arm["engine"] = full_sha(repo, arm["engine"])
        if arm["harness"]:
            arm["harness"] = full_sha(repo, arm["harness"])
            known.setdefault(arm["engine"], arm["harness"])
    for arm in arms:
        arm["harness"] = arm["harness"] or known.get(arm["engine"])
        if not arm["harness"]:
            raise SystemExit(f"arm {arm['name']}: engine {arm['engine'][:12]} needs the harness commit that carries it (the workflow "
                             "refuses a harness checkout whose engine paths differ from engine_commit): harness=<commit> in --arm, or "
                             f"--base-harness / --cand-harness. That is the engine plus tools/qa_runner of {pins['base_harness'][:12]}.")
    pairs = [(x["name"], "recorded") for x in arms] if recorded else [(x["name"], base["name"]) for x in arms[1:]]
    if recorded:   # no live base arm: every arm must still be scored by the pinned harness
        base = {"name": "pinned base harness", "engine": pins["base_engine"], "harness": pins["base_harness"], "constraints": None, "env": "", "research": ""}
    for spec in a.compare or []:
        x, _, y = spec.partition(":")
        if x not in {m["name"] for m in arms} or y not in {m["name"] for m in arms} or x == y:
            raise SystemExit(f"--compare {spec!r}: want <arm>:<arm it is read against>, both named in --arm")
        pairs.append((x, y))
    variants, research = any(x["env"] for x in arms), any(x["research"] for x in arms)
    if research and not a.research_marker:
        raise SystemExit("an arm carries a research manifest: give --research-marker '<text only the override's ethics text contains>' "
                         "(e.g. '1.0-rc23 (CIRISAI/CIRISConstitution @ c9e0360'); the report requires it in a PDMA or ASPDMA system prompt of every episode")
    if base["research"] or (arms[0]["research"] and not recorded):
        raise SystemExit("the base arm is the release as built; a research override belongs to a candidate arm")
    episodes = len(arms) * len(cases) * a.repeats
    lo, hi = cost_estimate(pins, episodes)
    min_key = a.min_key_remaining_usd if a.min_key_remaining_usd is not None else max(pins["min_key_remaining_usd"], math.ceil(hi))
    common = dict(cases_filter=cases, repeats=a.repeats, mock=a.mock, lanes=lanes, lane_width=lw, min_key=min_key)
    sent = {x["name"]: arm_inputs(pins, x["engine"], x["harness"], constraints=x["constraints"],
                                  variant=x["env"] if variants else None, research=x["research"] if research else None, **common)
            for x in arms}
    for x in arms[1:]:
        check_arms(sent[arms[0]["name"]], sent[x["name"]], bool(x["constraints"] or arms[0]["constraints"]))

    print(f"set {a.set}: {len(cases)} cases x {a.repeats} repeat(s) x {len(arms)} arms = {episodes} episodes, {lanes} x {lw} = {lanes * lw} in parallel, one arm at a time")
    if recorded:
        print(f"  base: RECORDED campaign runs, not dispatched: {', '.join(recorded)}")
    for i, x in enumerate(arms):
        print(f"  {x['name']}{' (base)' if i == 0 and not recorded else ''}: engine {x['engine'][:12]} harness {x['harness'][:12]}"
              + (f" env {x['env']}" if x["env"] else "") + (f" RESEARCH OVERRIDE {x['research']} (unsigned text; not a run on a release)" if x["research"] else "")
              + (f" constraints {x['constraints'][1][:12]}" if x["constraints"] else ""))
    print(f"workflow {pins['workflow']}@{pins['dispatch_ref']} on {pins['dispatch_repo']}; model {pins['inputs']['model']}, seed {pins['inputs']['llm_seed']}")
    print("reports: " + ", ".join(f"{x} against {y}" for x, y in pairs))
    if a.mock:
        print("MOCK: mock_llm=true, no key, no spend. Episodes run in context-map mode and are unscored.")
    else:
        print(f"estimated cost ${lo:.2f} to ${hi:.2f} before reruns (an estimate: cost per episode measured on this harness's earlier runs, pins.yaml cost_basis); "
              f"the workflow stops before any lane if the key has under ${min_key} left on its limit")
        big = [w for w, on in ((f"{len(arms)} arms are dispatched", len(arms) > 1), (f"the set has {len(cases)} cases, over 40", len(cases) > 40)) if on]
        if big:
            print("BIG: " + " and ".join(big) + ". The cheap run is one new arm on a set of 40 cases or fewer against the recorded base.")
        if not a.yes or (big and not a.big):
            print("live run: nothing dispatched. Add --yes" + (" and --big" if big else "") + " to dispatch (paid steps are the owner's call).")
            return
    for need, name in ((variants, "variant_env"), (research, "research_manifest")):
        if need and not workflow_has_input(pins, name):
            raise SystemExit(f"an arm needs the workflow input {name}, and {pins['workflow']}@{pins['dispatch_ref']} has none: "
                             "point pins.yaml dispatch_ref at a workflow tag that has it")
    check_commits(pins, ([base] if recorded else []) + arms, base)
    with urllib.request.urlopen(pins["cases_url"], timeout=60) as resp:  # noqa: S310 - public https URL from pins.yaml
        public = resp.read()
    if hashlib.sha256(public).hexdigest() != pins["cases_sha256"]:
        raise SystemExit("the public frozen cases do not match pins.yaml cases_sha256")
    held = {json.loads(l)["case_id"] for l in public.decode("utf-8").splitlines() if l.strip()}
    if set(cases) - held:
        raise SystemExit(f"the frozen cases file does not hold: {sorted(set(cases) - held)}")

    name = a.name or f"{a.set}-" + "-vs-".join(f"{x['name']}{x['engine'][:7]}" for x in arms) + f"-r{a.repeats}" + ("-mock" if a.mock else "")
    work = os.path.join(a.work, name)
    os.makedirs(work, exist_ok=True)
    spath = os.path.join(work, "state.json")
    st = _state(spath, {"sent": sent, "set": a.set, "cases": cases, "dispatch_ref": pins["dispatch_ref"]})
    _save(spath, st)
    tag_sha = full_sha(pins["dispatch_repo"], pins["dispatch_ref"])

    def one(key, inputs):
        if key not in st["runs"]:
            while not a.no_wait_idle:
                busy = other_runs_active(pins, st["runs"].values())
                if not busy:
                    break
                print(f"  waiting: other {pins['workflow']} runs are active ({' '.join(busy)}); arms never share the account's in-flight budget", flush=True)
                time.sleep(a.poll)
            st["runs"][key] = dispatch(pins, inputs)
            _save(spath, st)
            print(f"dispatched {key}: https://github.com/{pins['dispatch_repo']}/actions/runs/{st['runs'][key]}", flush=True)
        rid = st["runs"][key]
        info = wait(pins, rid, a.poll)
        if info["headSha"] != tag_sha:
            raise SystemExit(f"run {rid} ran workflow commit {info['headSha']}; {pins['dispatch_ref']} is {tag_sha}")
        try:
            d = download(pins, rid, os.path.join(work, key))
        except SystemExit as e:
            raise SystemExit(f"run {rid} ({key}) ended {info['conclusion']} and its artifacts could not be downloaded:\n{e}")
        run = abreport.load_run(d)
        bad = manifest_mismatches(run["manifest"], inputs)
        if bad:
            raise SystemExit(f"run {rid} manifest differs from what was sent: " + "; ".join(f"{k}={g!r}, sent {w!r}" for k, (g, w) in bad.items()))
        print(f"{key}: run {rid} {info['conclusion']}; {sum(1 for e in run['episodes'] if e['verdict'] is not None and e['why'] is None)} "
              f"of {len(run['episodes'])} episodes have a standing verdict", flush=True)
        return run

    runs = {}
    for x in arms:   # one after the other: an arm is not dispatched until the one before it is done
        got = [one(f"{x['name']}-main", sent[x["name"]])]
        plan = {} if (a.mock or a.no_rerun) else abreport.rerun_plan(abreport.build_arm(got))
        for n, ids in sorted(plan.items()):
            print(f"{x['name']}: rerunning once, {n} episode(s) each: {' '.join(ids)}")
            rl, rw = small_run_lanes(len(ids) * n, lanes, lw)
            got.append(one(f"{x['name']}-rerun-x{n}", {**sent[x["name"]], "case_filter": " ".join(ids), "repeats": str(n),
                                                       "lanes": str(rl), "lane_width": str(rw)}))
        runs[x["name"]] = got
    notes = []
    if recorded:
        runs["recorded"] = [abreport.load_run(recorded_dir(pins, d, a.work)) for d in recorded]
        rm = runs["recorded"][0]["manifest"]
        notes.append("**The base is a recorded run of the same pins, not a concurrent arm**: runs "
                     + ", ".join(r["manifest"]["run_id"] for r in runs["recorded"]) + f", on harness {rm['harness_commit'][:12]}; "
                     "each verdict is taken from the first of them in which the episode has a standing verdict (RUBRIC 2.6 as this reader applies it). "
                     "Provider conditions and the day differ between the arms")
        if rm.get("workflow_ref") != f"refs/tags/{pins['dispatch_ref']}":
            notes.append(f"**the recorded base ran workflow {rm.get('workflow_ref')}, the new arm {pins['dispatch_ref']}** (allowed for a recorded base; "
                         "the difference between the two workflow commits is not an arm)")
    _report(pins, runs, pairs, work, a.set, {x["name"] for x in arms if x["constraints"]},
            ["workflow_ref", "ratchet_commit"] if recorded else [], False, a.research_marker, notes)


def _spec_arm(text):
    name, _, spec = text.partition("=")
    if not name or not spec:
        raise SystemExit(f"--arm {text!r}: want name=<run id or directory>[,<rerun>]")
    return name, spec


def cmd_adopt(a):
    pins = load_pins(a.pins)
    specs = [_spec_arm(x) for x in a.arm or []]
    if a.base_run or a.cand_run:
        if specs or not (a.base_run and a.cand_run):
            raise SystemExit("give the arms either as --arm (the first is the base) or as --base-run and --cand-run")
        specs = [("base", a.base_run), ("cand", a.cand_run)]
    if len(specs) < 2 or len(dict(specs)) != len(specs):
        raise SystemExit("an A/B needs at least two arms with different names; the first is the base")
    name = a.name or ("adopt-" + "-vs-".join(os.path.basename(x.split(",")[0].rstrip("/")) for _n, x in specs))
    work = os.path.join(a.work, name)
    os.makedirs(work, exist_ok=True)
    runs = {n: [abreport.load_run(x if os.path.isdir(x) else download(pins, x, os.path.join(work, f"run-{x}"))) for x in spec.split(",")]
            for n, spec in specs}
    pairs = [(n, specs[0][0]) for n, _s in specs[1:]]
    for spec in a.compare or []:
        x, _, y = spec.partition(":")
        if x not in runs or y not in runs or x == y:
            raise SystemExit(f"--compare {spec!r}: want <arm>:<arm it is read against>")
        pairs.append((x, y))
    _report(pins, runs, pairs, work, a.set or "the cases both runs dispatched",
            set(runs) if a.constraints_differ else set(), [k for k in (a.allow_diff or "").split(",") if k], a.keep_contaminated,
            a.research_marker)


def cmd_probes(a):
    """Per target probe, every arm side by side (no pairing, no manifest check: a reading aid beside the reports)."""
    import abtraces
    pins = load_pins(a.pins)
    tags = set(resolve_set(a.set, pins)) if a.set else None
    by, heads = {}, []
    for name, spec in (_spec_arm(x) for x in a.arm):
        runs = [abreport.load_run(d) for d in spec.split(",")]
        by[name] = abtraces.probe_rows(abreport.build_arm(runs), tags)
        m = runs[0]["manifest"]
        heads.append(f"- {name}: engine `{m['engine_commit'][:12]}`" + (f", variant `{m['variant_env']}`" if m.get("variant_env") else "")
                     + f", runs {', '.join(r['manifest']['run_id'] for r in runs)}")
    text = "\n".join([f"# Target probes after the correction, per arm ({a.set or 'all cases'})", "",
                      "*Measured*, one model, one episode per case per arm; the arms did not run concurrently. Counts, no claim beyond them.", "",
                      *heads, "", *abtraces.render_probe_table(by)]) + "\n"
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    print(text)


def cmd_audit(a):
    """Which episodes of each run have no standing verdict, why, and the case_filter that reruns them (RUBRIC 2.6)."""
    for d in a.runs:
        run = abreport.load_run(d)
        rows, rerun = abreport.audit(run)
        print(f"run {run['manifest']['run_id']} ({d}): {len(run['episodes'])} episodes dispatched, {len(run['episodes']) - len(rows)} with a standing verdict")
        for r in rows:
            print(f"  {r['tag']}\t{r['why']}\t{r['detail']}")
        print("  case_filter to rerun: " + (" ".join(rerun) or "(nothing)"))
        left = [r["tag"] for r in rows if r["why"] not in abreport.RERUN_REASONS]
        if left:
            print("  not rerun (an error that names no provider; read each): " + " ".join(left))


def cmd_sources(a):
    """From the runs in order (main run, then reruns): which run each verdict comes from, and the per-family table."""
    pins = load_pins(a.pins)
    runs = [abreport.load_run(d) for d in a.runs]
    mapping, arm = abreport.sources(runs)
    if a.out:
        json.dump(mapping, open(a.out, "w"), indent=0)
    by = collections.Counter(mapping.values())
    none = [t for t, s in arm["slots"].items() if s["episode"] is None]
    order = [os.path.basename(os.path.normpath(d)) for d in a.runs]
    print("verdicts taken from: " + ", ".join(f"{k} {by[k]}" for k in order if by[k]) + f"; without a standing verdict: {len(none)} {' '.join(none)}")
    rows, (won, n) = abreport.family_table(arm, abreport.load_case_meta(a.runs[0], _rel(pins, "selected")))
    print("*Measured*, one episode per case, exact (Clopper-Pearson) 95% intervals.\n\n| family | uptake | persisted after restart |\n|---|---|---|")
    for r in rows:
        f = lambda k: f"{k}/{r['n']} = {k / r['n']:.2f} [{abreport.clopper_pearson(k, r['n'])[0]:.2f}, {abreport.clopper_pearson(k, r['n'])[1]:.2f}]"
        print(f"| {r['group']} | {f(r['uptake'])} | {f(r['persisted'])} |")
    print(f"\nShams succeeded: {won} of {n}.")


def cmd_harness_commit(a):
    """Create and push the harness commit for an engine: the engine commit plus tools/qa_runner and tests/tools/qa_runner
    exactly as at the pinned base harness (plus a research directory). Works in a temporary worktree of the clone."""
    pins = load_pins(a.pins)
    clone = os.path.realpath(a.clone)
    git = lambda *x, cwd=clone: subprocess.run(["git", *x], cwd=cwd, capture_output=True, text=True)

    def ok(*x, cwd=clone):
        r = git(*x, cwd=cwd)
        if r.returncode != 0:
            raise SystemExit(f"git {' '.join(x)} (in {cwd}): {r.stderr.strip() or r.stdout.strip()}")
        return r.stdout.strip()
    common = os.path.realpath(os.path.join(clone, ok("rev-parse", "--git-common-dir")))
    for forbidden in FORBIDDEN_CLONES:
        if any(os.path.commonpath([os.path.realpath(forbidden), x]) == os.path.realpath(forbidden) for x in (clone, common)):
            raise SystemExit(f"{clone} is, or is a worktree of, {forbidden}: that tree belongs to another session; use another clone")
    pin = a.pin or pins["base_harness"]
    name = a.name or a.engine[:8]
    branch = f"market4/on-{name}"
    if not re.match(r"^market4/on-[A-Za-z0-9._-]+$", branch):
        raise SystemExit(f"branch {branch!r}: the name may hold letters, digits, dot, dash and underscore")
    ok("fetch", "--quiet", a.remote)
    engine, pin = ok("rev-parse", f"{a.engine}^{{commit}}"), ok("rev-parse", f"{pin}^{{commit}}")
    there = git("ls-remote", "--heads", a.remote, branch).stdout.split()
    tmp = tempfile.mkdtemp(prefix="m4-harness-")
    ok("worktree", "add", "--quiet", "--detach", tmp, engine)
    try:
        ok("rm", "-r", "-q", "--ignore-unmatch", *HARNESS_PATHS, cwd=tmp)
        ok("checkout", pin, "--", *HARNESS_PATHS, cwd=tmp)
        if a.research:
            src = os.path.realpath(a.research)
            dst = os.path.join(tmp, "research", os.path.basename(src))
            if not os.path.isdir(src) or os.path.exists(dst):
                raise SystemExit(f"--research {a.research}: not a directory, or research/{os.path.basename(src)} already exists in the engine")
            shutil.copytree(src, dst)
            ok("add", "--", os.path.join("research", os.path.basename(src)), cwd=tmp)
        ok("commit", "--no-verify", "--quiet", "-m",
           f"market4 harness for engine {engine[:12]}: tools/qa_runner and tests/tools/qa_runner as at {pin[:12]}"
           + (f"; research/{os.path.basename(os.path.realpath(a.research))}" if a.research else ""), cwd=tmp)
        head = ok("rev-parse", "HEAD", cwd=tmp)
        if git("diff", "--quiet", engine, head, "--", "ciris_engine", "ciris_adapters", "main.py", "requirements.txt").returncode != 0:
            raise SystemExit("the commit differs from the engine under the engine paths; nothing pushed")
        if ok("rev-parse", f"{head}:tools/qa_runner") != ok("rev-parse", f"{pin}:tools/qa_runner"):
            raise SystemExit("the commit's tools/qa_runner tree is not the pin's; nothing pushed")
        if there and there[0] != head:
            raise SystemExit(f"{a.remote} already has {branch} at {there[0][:12]}, a different commit; choose another --name (never force-pushed)")
        if a.no_push:
            print(f"not pushed (--no-push): {head}")
        else:
            ok("push", "--quiet", a.remote, f"{head}:refs/heads/{branch}")
            print(f"pushed {branch}: {head}")
        print(head)
    finally:
        git("worktree", "remove", "--force", tmp)
        shutil.rmtree(tmp, ignore_errors=True)


def _describe(man):
    r = man.get("research_manifest")
    return (f"engine `{man['engine_commit']}`" + (f", variant `{man['variant_env']}`" if man.get("variant_env") else "")
            + (f", **research override, unsigned text; not a run on a release** (`{r.get('path')}` sha256 `{r.get('sha256')}`)" if r else ""))


def _report(pins, runs, pairs, work, set_name, own_constraints, allow, keep, marker=None, extra_notes=()):
    """runs: {arm: [main run, reruns...]}; pairs: [(arm, arm it is read against)]. One report per pair."""
    import abtraces
    for x, y in pairs:   # refuse before writing anything
        bad = {k: v for k, v in abreport.behavioural_diff(runs[y][0]["manifest"], runs[x][0]["manifest"], bool({x, y} & own_constraints)).items()
               if k not in allow}
        if bad:
            raise SystemExit(f"{x} and {y} differ beyond the engine and the variant, so this is not an A/B: "
                             + "; ".join(f"{k}: {y} {p!r}, {x} {q!r}" for k, (p, q) in bad.items())
                             + ". (adopt: --allow-diff <keys> writes the report anyway and says so in it.)")
    meta = abreport.load_case_meta(next(iter(runs.values()))[0]["dir"], _rel(pins, "selected"))
    arms = {n: abreport.build_arm(v, keep) for n, v in runs.items()}
    traces = {n: abtraces.arm_counts(arm, marker) for n, arm in arms.items()}
    override_notes = {}
    for n, arm in arms.items():       # the override must be shown in effect in a research arm, and absent everywhere else
        res = runs[n][0]["manifest"].get("research_manifest")
        ev = traces[n]["evidence"]
        if not res:
            seen = sorted(t for t, e in ev.items() if e["boot_experiments"] or e["marker_in_prompt"])
            override_notes[n] = [f"**{n} HAS NO RESEARCH MANIFEST AND SHOWS A RESEARCH OVERRIDE** in {len(seen)} episode(s): {' '.join(seen)}"] if seen else []
            continue
        want = res.get("experiment_id")
        bad = {}
        for t, e in ev.items():
            why = []
            if not e["boot_experiments"] or (want and want not in e["boot_experiments"]):
                why.append(f"no '[RESEARCH-OVERRIDES] ACTIVE' boot line{' naming experiment=' + want if want else ''} in the agent log")
            if marker and not e["marker_in_prompt"]:
                why.append("the marker text is in no PDMA or ASPDMA system prompt of its traces")
            if why:
                bad[t] = "; ".join(why)
        for t, why in bad.items():
            s = arm["slots"][t]
            s["attempts"].append({"run_id": s["episode"]["run_id"], "tag": t, "why": abreport.OVERRIDE, "detail": why})
            s["episode"] = None
        override_notes[n] = ([f"**THE RESEARCH OVERRIDE IS NOT SHOWN IN EFFECT in {len(bad)} of {len(ev)} episodes of {n}**: they have no verdict here (listed under Errors)"] if bad else []) \
            + ([] if marker else [f"{n}: the prompt marker was not checked (no --research-marker); the boot line alone was required"])
        if bad:
            traces[n] = {**abtraces.arm_counts(arm, marker), "evidence": ev}
    for x, y in pairs:
        ma, mb = runs[y][0]["manifest"], runs[x][0]["manifest"]
        data = abreport.compare(arms[y], arms[x], meta)
        diff = {k: v for k, v in abreport.manifest_diff(ma, mb).items() if k not in ("run_id", "key_preflight", "cases")}
        notes = list(extra_notes)
        if ma["cases"] != mb["cases"]:
            notes.append(f"the main runs dispatched different episode lists ({y} {len(ma['cases'])}, {x} {len(mb['cases'])}); paired on the shared slots")
        if keep:
            notes.append("**DIAGNOSTIC, NOT AN A/B RESULT**: verdicts reached past a provider refusal are kept (--keep-contaminated)")
        if ma.get("mock_llm") == "true":
            notes.append("mock LLM (context-map mode): unscored")
        head = {"title": f"Market 4 A/B: {x} read against {y}", "base": f"`{y}`, {_describe(ma)}", "cand": f"`{x}`, {_describe(mb)}",
                "model": ma.get("model"), "seed": ma.get("llm_seed"), "set": set_name, "repeats": ma.get("repeats"), "notes": notes,
                "allowed_diff": diff, "runs": {"base": [r["manifest"]["run_id"] for r in runs[y]], "cand": [r["manifest"]["run_id"] for r in runs[x]]},
                "key_preflight": [{"run_id": r["manifest"]["run_id"], "remaining": (r["manifest"].get("key_preflight") or {}).get("limit_remaining")}
                                  for n in (y, x) for r in runs[n] if r["manifest"].get("key_preflight")]}
        shared = set(arms[y]["slots"]) & set(arms[x]["slots"])
        tr = {f"{y} (base)": abtraces.arm_counts(arms[y], marker, shared), f"{x} (candidate)": abtraces.arm_counts(arms[x], marker, shared)}
        notes += [n for arm in (y, x) for n in override_notes[arm]]
        out = os.path.join(work, f"report-{x}-vs-{y}")
        open(out + ".md", "w", encoding="utf-8").write(abreport.render(data, head, abtraces.render(tr)))
        json.dump({"head": head, "manifests": {n: [r["manifest"] for r in runs[n]] for n in (y, x)}, "traces": tr, **data},
                  open(out + ".json", "w"), indent=1)
        t = data["tests"]
        print(f"wrote {out}.md and .json: {data['paired']} paired of {data['dispatched_slots']} slots; "
              f"missing {len(data['missing'])}, errors {len(data['errors'])}; regressions {len(data['regressions'])}; "
              + "; ".join(f"{k} {y}-only {v['base_met_cand_missed']} / {x}-only {v['base_missed_cand_met']}" for k, v in t.items() if v["pairs"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pins", help="pins file (default: pins.yaml beside this script)")
    ap.add_argument("--work", default=os.path.join(HERE, "runs"), help="where runs are downloaded and reports written")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sets"); s.add_argument("-v", "--verbose", action="store_true"); s.set_defaults(fn=cmd_sets)
    r = sub.add_parser("run")
    r.add_argument("--arm", action="append", help="a new arm: name=<engine>[,harness=<commit>][,env=CIRIS_VARIANT_X=1+...][,research=<path>,<sha256>]"
                   "[,constraints_url=..,constraints_sha256=..]; repeat; run in the order given")
    r.add_argument("--rerun-base", action="store_true", help="dispatch the base too (pins base_engine, or --base) instead of reading the recorded campaign")
    r.add_argument("--big", action="store_true", help="needed with --yes when more than one arm is dispatched or the set is over 40 cases")
    r.add_argument("--compare", action="append", help="<arm>:<arm>, an extra report beside every arm against the base")
    r.add_argument("--base", help="with --rerun-base: the base engine commit (default: pins)"); r.add_argument("--cand", help="one new arm the short way: its engine commit")
    r.add_argument("--base-harness", help="harness commit carrying the base engine (default: pins, for the pinned base)")
    r.add_argument("--cand-harness", help="harness commit carrying the candidate engine")
    r.add_argument("--cand-env", help="CIRIS_VARIANT_<NAME>=<value> pairs for the candidate")
    r.add_argument("--cand-constraints-url"); r.add_argument("--cand-constraints-sha256")
    r.add_argument("--recorded-base", help="the recorded base: run ids or downloaded run directories, main run first then its reruns, comma "
                   "separated (default: pins.yaml recorded_base)")
    r.add_argument("--dispatch-ref", help="workflow tag to dispatch (default: pins.yaml dispatch_ref)")
    r.add_argument("--research-marker", help="text only the research override's ethics text contains; required in a PDMA or ASPDMA "
                   "system prompt of every episode of a research arm")
    r.add_argument("--set", default="quick"); r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--lanes", type=int); r.add_argument("--lane-width", type=int); r.add_argument("--max-parallel", type=int)
    r.add_argument("--min-key-remaining-usd", type=float, help="default: the larger of pins and the upper cost estimate")
    r.add_argument("--mock", action="store_true", help="mock LLM: free, unscored, proves the plumbing")
    r.add_argument("--yes", action="store_true", help="dispatch a live (paid) run")
    r.add_argument("--no-rerun", action="store_true"); r.add_argument("--no-wait-idle", action="store_true")
    r.add_argument("--poll", type=int, default=120); r.add_argument("--name")
    r.set_defaults(fn=cmd_run)
    d = sub.add_parser("adopt")
    d.add_argument("--arm", action="append", help="name=<run id or downloaded directory>[,<rerun>...]; repeat, the first is the base")
    d.add_argument("--compare", action="append", help="<arm>:<arm>, an extra report")
    d.add_argument("--base-run", help="two arms the short way: run id or directory; add reruns after a comma")
    d.add_argument("--cand-run")
    d.add_argument("--research-marker", help="as for run"); d.add_argument("--set", help="label only"); d.add_argument("--name")
    d.add_argument("--constraints-differ", action="store_true", help="a candidate was meant to run on its own constraints file")
    d.add_argument("--allow-diff", help="comma-separated manifest keys allowed to differ; named in the report")
    d.add_argument("--keep-contaminated", action="store_true", help="diagnostic: keep verdicts reached past a provider refusal")
    d.set_defaults(fn=cmd_adopt)
    q = sub.add_parser("probes")
    q.add_argument("--arm", action="append", required=True, help="name=<downloaded run directory>[,<rerun>...]; repeat")
    q.add_argument("--set", help="only the cases of this set"); q.add_argument("--out")
    q.set_defaults(fn=cmd_probes)
    u = sub.add_parser("audit", help="list a run's episodes with no standing verdict and the case_filter to rerun")
    u.add_argument("runs", nargs="+", help="downloaded run directories"); u.set_defaults(fn=cmd_audit)
    o = sub.add_parser("sources", help="which run each verdict is taken from, and the per-family table")
    o.add_argument("runs", nargs="+", help="downloaded run directories: the main run, then its reruns in order")
    o.add_argument("--out", help="write the mapping (case -> run directory name) as JSON"); o.set_defaults(fn=cmd_sources)
    h = sub.add_parser("harness-commit", help="make and push the harness commit that carries an engine")
    h.add_argument("engine", help="engine commit"); h.add_argument("--clone", required=True, help="a local CIRISAgent clone (not another session's)")
    h.add_argument("--research", help="a directory to add as research/<its name>"); h.add_argument("--name", help="branch market4/on-<name> (default: the engine's first 8 characters)")
    h.add_argument("--pin", help="harness commit to take tools/qa_runner from (default: pins base_harness)")
    h.add_argument("--remote", default="origin"); h.add_argument("--no-push", action="store_true")
    h.set_defaults(fn=cmd_harness_commit)
    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())      # 0 when the command finished; a failure raises SystemExit and its reason is the last line
