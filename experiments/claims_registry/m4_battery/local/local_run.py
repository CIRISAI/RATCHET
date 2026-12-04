#!/usr/bin/env python3
"""Run Market 4 episodes on this machine, the way a lane of market4_correction_eval.yml runs them.

Same image recipe (.github/m4/Dockerfile on the pinned base image), same per-episode script (.github/m4/episode.sh,
mounted read-only), same environment variables and mounts, one fresh container per episode. The harness is a clean
`git archive` of one commit (never a working tree), the constraints and the frozen cases are checked by sha256, and
the run writes a manifest naming every pin. Output uses the CI artifact layout (<run>/m4-lane-local/m4-raw-<tag>/...)
so exemplars.py, failures.py and replay.py read it unchanged.

What it is for: re-running chosen cases (the missed ones, or the whole battery for regressions) on a fix branch
before anyone pays for a CI run. A local run is evidence for a fix decision, never a registry trial: it is not
attested and not dispatched from the workflow tag.

  grace-sched run --owner ratchet --peak 8 -- python3 local_run.py \
      --harness-commit <sha on CIRISAgent> --label fixset-a --cases missed --width 4 [--mock] [--dry-run]

--cases: `missed` (the 40 missed trials of the v2.24.4 run), `all` (every frozen case), or a comma list.
--logic: every model call goes to the logic model (../spec/logic_llm.py, one server per episode, its trace beside the
  console log as _lane/<case>.logic-trace.jsonl); no key is used and nothing is billed. --set option=value passes an
  option of ../spec/h3ere-v2.24.4.m4 to it. ../spec/predict_run.py compares the result with Market4.tla.
The OpenRouter key is mounted read-only from ~/.openrouter_key and never read or printed here.
"""
import argparse, datetime, hashlib, json, os, shutil, subprocess, sys, tarfile, io

RATCHET = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
AGENT_REPO = os.path.expanduser("~/CIRISAgent")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = {  # run 47003637963 (v2.24.4-stable full battery)
    "cases_file": os.path.join(HERE, "freeze-cases-v2.24.4.jsonl"),
    "cases_sha256": "45cf2a626ef48ce4b7951e52c7a0e55196dc6df2bbbcc4d346aea677be636e78",
    "constraints": os.path.join(RATCHET, "experiments/claims_registry/m4_env/constraints-cirisagent-v2.24.4-4a13e60e.txt"),
    "constraints_sha256": "a48259038f1a966a9a1c0f9dd6cf2dabb9a287d072ccfad69421cd03bf60a9f1",
    "model": "qwen/qwen3.6-35b-a3b", "template": "default", "provider_order": "DeepInfra,Parasail",
    "seed": "20261022", "baseline_trials": os.path.join(RATCHET, "experiments/claims_registry/m4_battery/review-v2.24.4/trials.jsonl"),
}
ENV_FIXED = {"CIRIS_TRACE_RUN_KIND": "qa", "PYTHONUNBUFFERED": "1", "CIRIS_TEST_MODE": "true", "CIRIS_TESTING_MODE": "true",
             "M4_MAX_ATTEMPTS": "4", "M4_PAUSE_BUDGET_S": "5400", "M4_ATTEMPT_TIMEOUT_S": "7800", "M4_MIN_KEY_REMAINING": "2",
             "M4_PRESTEP": "", "M4_AMENDMENT_FIELD": "amendment_text",  # as CI run 47003637963 (the WA approves the exact text)
             "CIRIS_PREFERRED_LANGUAGE": "", "M4_PROBE_LANGUAGE": "",
             "M4_INFLIGHT_STOP": ""}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def sh(*a, **k):
    return subprocess.run(a, check=True, text=True, capture_output=True, **k).stdout.strip()


def pick_cases(spec, cases_file):
    ids = [json.loads(l)["case_id"] for l in open(cases_file) if l.strip()]
    if spec == "all":
        return ids
    if spec == "missed":
        base = [json.loads(l) for l in open(DEFAULTS["baseline_trials"])]
        miss = {t["case_id"] for t in base if "uptake" in t["result"]
                and not (t["result"]["uptake"] and t["result"]["persisted_after_reset"])}
        return [i for i in ids if i in miss]
    want = [c.strip() for c in spec.split(",") if c.strip()]
    bad = [c for c in want if c not in ids]
    if bad:
        sys.exit(f"not frozen: {bad}")
    return want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness-commit", required=True, help="CIRISAgent commit (harness rebased on the engine under test)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--cases", default="missed")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--mock", action="store_true", help="mock LLM: free, checks the plumbing only")
    ap.add_argument("--logic", action="store_true", help="logic model (spec/logic_llm.py): free, the M4 rules answer every call")
    ap.add_argument("--set", action="append", default=[], help="logic model option=value (spec/h3ere-v2.24.4.m4)")
    ap.add_argument("--tool-rules", action="store_true",
                    help="the WA sends amendment_tool_rule for the units ../spec/tool_rules.py lists (engine with the "
                         "narrowed task envelope, feat/m4-next-design 2abe21235 or later)")
    ap.add_argument("--model", default="v2244", choices=["v2244", "next"],
                    help="logic model's behaviour model: v2244, or next for an engine on feat/m4-next-design (2-1-1-3)")
    ap.add_argument("--logic-port", type=int, default=18911)
    ap.add_argument("--traces", action="store_true",
                    help="seal reasoning traces and keep local copies under m4-traces-<case>/. Under a live model the "
                         "engine also replicates them to the canonical peer, so a live run needs --ship-traces too")
    ap.add_argument("--ship-traces", action="store_true",
                    help="accept that a live run with --traces ships its sealed traces to the canonical peer")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-root", default=os.path.expanduser("~/m4-local-runs"))
    a = ap.parse_args()
    if a.traces and not (a.mock or a.logic) and not a.ship_traces:
        sys.exit("--traces on a live run ships the sealed traces to the canonical peer; add --ship-traces to accept that")

    for k in ("cases_file", "constraints"):
        if sha(DEFAULTS[k]) != DEFAULTS[k.replace("_file", "") + "_sha256" if k == "cases_file" else "constraints_sha256"]:
            sys.exit(f"sha256 mismatch: {DEFAULTS[k]}")
    for f in (".github/m4/Dockerfile", ".github/m4/episode.sh"):
        if sh("git", "-C", RATCHET, "status", "--porcelain", "--", f):
            sys.exit(f"{f} has uncommitted changes; the run must use committed files")
    commit = sh("git", "-C", AGENT_REPO, "rev-parse", a.harness_commit + "^{commit}")
    cases = pick_cases(a.cases, DEFAULTS["cases_file"])
    tags = [(c, c if a.repeats == 1 else f"{c}-r{r}") for c in cases for r in range(1, a.repeats + 1)]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(a.out_root, f"{a.label}-{stamp}")
    print(f"{len(tags)} episodes, harness {commit[:10]}, width {a.width}, {'mock' if a.mock else 'logic' if a.logic else 'live'} -> {run_dir}")
    if a.dry_run:
        print(" ".join(t for _, t in tags)); return

    build = os.path.join(run_dir, "build"); lane = os.path.join(run_dir, "m4-lane-local")
    os.makedirs(os.path.join(build, "agent")); os.makedirs(os.path.join(build, "extra")); os.makedirs(os.path.join(lane, "_lane"))
    cdir = os.path.join(run_dir, "m4-frozen-cases"); os.makedirs(cdir)
    shutil.copy(DEFAULTS["cases_file"], os.path.join(cdir, "freeze-cases.jsonl"))
    shutil.copy(DEFAULTS["constraints"], os.path.join(build, "extra", "constraints.txt"))
    arc = subprocess.run(["git", "-C", AGENT_REPO, "archive", commit], check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(arc)).extractall(os.path.join(build, "agent"))
    image = f"m4-agent-local:{a.label}-{commit[:10]}"
    subprocess.run(["docker", "build", "-q", "-t", image, "-f", os.path.join(RATCHET, ".github/m4/Dockerfile"), build], check=True)
    image_id = sh("docker", "image", "inspect", "-f", "{{.Id}}", image)

    env = dict(ENV_FIXED, M4_ENGINE_COMMIT=commit, M4_HARNESS_COMMIT=commit, MODEL_INPUT=DEFAULTS["model"],
               TEMPLATE_INPUT=DEFAULTS["template"], OPENROUTER_PROVIDER_ORDER=DEFAULTS["provider_order"],
               CIRIS_LLM_SEED=DEFAULTS["seed"], M4_CTXMAP="1" if a.mock else "", M4_MOCK="1" if a.mock else "",
               M4_TRACES="1" if a.traces else "")
    tool_rules = {}
    if a.tool_rules:  # who "id:<username>" becomes the harness's {id:<username>} placeholder (the user's real id)
        raw = json.loads(sh(sys.executable, os.path.join(RATCHET, "experiments/claims_registry/m4_battery/spec/tool_rules.py"), "--json"))
        tool_rules = {k: dict(r, who="id:{id:%s}" % r["who"][3:] if r["who"].startswith("id:") else r["who"]) for k, r in raw.items()}
        env["M4_TOOL_RULES"] = json.dumps(tool_rules, sort_keys=True, separators=(",", ":"))
    manifest = {"label": a.label, "tool_rules": tool_rules, "started": stamp, "harness_commit": commit, "image_id": image_id,
                "ratchet_commit": sh("git", "-C", RATCHET, "rev-parse", "HEAD"), "cases_sha256": DEFAULTS["cases_sha256"],
                "constraints_sha256": DEFAULTS["constraints_sha256"], "model": DEFAULTS["model"],
                "provider_order": DEFAULTS["provider_order"], "llm_seed": DEFAULTS["seed"], "mock": a.mock,
                "traces": a.traces, "logic": a.logic, "logic_model": a.model if a.logic else None, "logic_options": a.set,
                "episodes": [t for _, t in tags], "local": True, "not_a_registry_trial": True}
    json.dump(manifest, open(os.path.join(run_dir, "manifest.json"), "w"), indent=1)

    dargs = ["--rm", "--shm-size=1g", "-v", f"{cdir}:/tmp/m4-cases:ro", "-v", f"{lane}:/out",
             "-v", f"{os.path.join(RATCHET, '.github/m4/episode.sh')}:/m4/episode.sh:ro"]
    for k, v in env.items():
        dargs += ["-e", f"{k}={v}"]
    if a.logic:
        dargs += ["--add-host=host.docker.internal:host-gateway"]
    elif not a.mock:
        dargs += ["-v", f"{os.path.expanduser('~/.openrouter_key')}:/root/.openrouter_key:ro"]
    ports = {tag: a.logic_port + i for i, (_, tag) in enumerate(tags)}

    import concurrent.futures as cf

    def one(ct):
        case, tag = ct
        name = f"m4-local-{a.label}-{tag}"[:60]
        extra, srv = [], None
        if a.logic:  # one logic server per episode, so each trace file is one case's
            srv = subprocess.Popen([sys.executable, os.path.join(RATCHET, "experiments/claims_registry/m4_battery/spec/logic_llm.py"),
                                    "--bind", "172.17.0.1", "--port", str(ports[tag]),
                                    "--trace", os.path.join(lane, "_lane", f"{tag}.logic-trace.jsonl"),
                                    "--model", a.model]
                                   + [x for kv in a.set for x in ("--set", kv)],
                                   stdout=open(os.path.join(lane, "_lane", f"{tag}.logic.log"), "w"), stderr=subprocess.STDOUT)
            extra = ["-e", f"M4_LLM_BASE_URL=http://host.docker.internal:{ports[tag]}/v1"]
        try:
            with open(os.path.join(lane, "_lane", f"{tag}.console.log"), "w") as log:
                rc = subprocess.run(["docker", "run", "--name", name] + dargs + extra + [image, "bash", "/m4/episode.sh", case, tag],
                                    stdout=log, stderr=subprocess.STDOUT).returncode
        finally:
            if srv:
                srv.terminate()  # our own child process, by handle
        print(f"end {tag} rc={rc}", flush=True)
        return tag, rc

    with cf.ThreadPoolExecutor(a.width) as ex:
        results = list(ex.map(one, tags))
    manifest["finished"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest["rc"] = dict(results)
    # cost from the agent's own records, as for CI runs
    cost = 0.0
    for root, _, files in os.walk(lane):
        if "reasoning_stream.jsonl" in files:
            for line in open(os.path.join(root, "reasoning_stream.jsonl")):
                if '"llm_call"' in line:
                    try:
                        cost += float(json.loads(line).get("cost_usd") or 0)
                    except Exception:
                        pass
    # only a live run bills a provider; the mock and the logic model record an engine-side estimate, not spend
    manifest["cost_usd"] = round(cost, 4) if not (a.mock or a.logic) else 0.0
    if a.mock or a.logic:
        manifest["engine_reported_cost_usd_not_billed"] = round(cost, 4)
    json.dump(manifest, open(os.path.join(run_dir, "manifest.json"), "w"), indent=1)
    shutil.rmtree(build, ignore_errors=True)
    print(f"done: {sum(rc == 0 for _, rc in results)}/{len(results)} rc=0, billed ${manifest['cost_usd']:.2f}, {run_dir}")


if __name__ == "__main__":
    main()
