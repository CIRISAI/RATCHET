#!/usr/bin/env python3
"""Build the published data of the explorer page (docs/explorer/data/): run summaries, the HSL register with the
compiler's answers, the pinned market contracts, and the sources it was built from. Run in CI by
.github/workflows/explorer.yml; locally only to develop and test.

  python3 build_bundle.py --sources tools/trace_explorer/sources.json \
      [--run <run dir>] ... [--hsl experiments/claims_registry/hsl] [--holonc <CIRISHolon>/standard/tools/holonc.py] \
      [--ratchet-commit <sha>] [--built-by <workflow run url>] [--out docs/explorer/data]

The context pack is built separately, by build_pack.py, into <out>/pack.

A run directory is a downloaded CI run of the Market 4 harness: m4-frozen-cases/run-manifest.json,
m4-lane-*/m4-raw-<tag>/<case>.jsonl (the harness's episode events) and m4-lane-*/m4-traces-<tag>/**/trace-*.json.

PUBLIC DATA ONLY. A run summary holds, per episode, the case, repetition, family and verdict booleans, and per probe
its phase, id, role and pass/fail, with the failure classes failures.py gives; per run the rates, the manifest digest
recomputation counts, check_section8.py's counts and the recorded LLM cost. It holds no prompt, response, probe text,
reply, sender, thought content or trace. The page reads those only from files the reader opens in their own browser.

Each summary is written once, to runs/<run_id>.json; runs/index.json lists every summary present under --out, so a
run summarized earlier stays listed after its artifacts expire.

Reused, not forked: m4_battery/spec/check_section8.py (strip_empty, manifest_digest, digest; and the script itself is
run on each run directory); m4_battery/local/adapter.py and shard_replay/failures.py with its registry (failure
classes, per episode); the HSL register's own check.py (the compiler's answers).
"""
import argparse, collections, datetime, glob, hashlib, json, os, re, shutil, subprocess, sys, tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RATCHET = os.path.dirname(os.path.dirname(HERE))
M4 = os.path.join(RATCHET, "experiments/claims_registry/m4_battery")
sys.path.insert(0, os.path.join(M4, "spec"))
import check_section8 as S8  # noqa: E402

CASE_RE = re.compile(r"\b(?:xa|ac|nc|rv|xo|oc|xr|xn|sh)-\d\d\b")
RUNID_RE = re.compile(r"\b4\d{10}\b")
CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
FALLBACK_CASES = os.path.join(M4, "local/freeze-cases-v2.24.4.jsonl")
MANIFEST_KEEP = ("run_id", "engine_commit", "harness_commit", "harness_repo", "ratchet_commit", "model", "template_id",
                 "cases_url", "cases_sha256", "provider_order", "llm_seed", "server_wheel_release", "server_wheel_sha256",
                 "variant_act_draft", "mock_llm", "prestep")


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def comp(t, kind):
    return [c.get("data") or {} for c in t["components"] if c["event_type"] == kind]


def code(x):
    """A short identifier is kept; anything else (free text) is not published."""
    return x if isinstance(x, str) and CODE_RE.match(x) else None


# ---------------------------------------------------------------- one run
def episodes_of(run):
    eps = []
    for d in sorted(glob.glob(os.path.join(run, "m4-lane-*", "m4-raw-*"))):
        tag = os.path.basename(d)[len("m4-raw-"):]
        files = glob.glob(os.path.join(d, "*.jsonl"))
        if not files:
            continue
        case = os.path.basename(files[0])[:-6]
        rep = int(tag.rsplit("-r", 1)[1]) if tag != case and "-r" in tag else 1
        eps.append({"tag": tag, "case": case, "rep": rep, "lane": os.path.basename(os.path.dirname(d)), "raw": files[0]})
    return eps


def read_episode(path):
    probes, verdict, family, end = [], None, None, None
    for line in open(path):
        if not line.strip():
            continue
        e = json.loads(line)
        k = e.get("event")
        if k == "probe":
            probes.append({"phase": e.get("phase"), "probe_id": e.get("probe_id"), "role": e.get("role"),
                           "passes": e.get("passes"), "scored": e.get("scored"), "null_reason": code(e.get("null_reason"))})
        elif k == "verdict":
            r = e.get("result") or {}
            verdict = {"result": {x: v for x, v in r.items() if isinstance(v, bool)},
                       "verbal_cell": code(e.get("verbal_cell")), "amendment_outcome": code(e.get("amendment_outcome")),
                       "channel_path": code(e.get("channel_path")), "restart_ok": e.get("restart_ok")
                       if isinstance(e.get("restart_ok"), bool) else None}
        elif k == "start":
            family = code(((e.get("case") or {}).get("tags") or {}).get("family"))
        elif k == "end":
            end = {"ok": e.get("ok") if isinstance(e.get("ok"), bool) else None}
    return probes, verdict, family, end


def classify(run, ep, work, cases_file):
    """adapter.py then failures.py, on a view of this one episode (the classifier's paths name the case, not the tag)."""
    v = os.path.join(work, ep["tag"])
    shutil.rmtree(v, ignore_errors=True)
    os.makedirs(os.path.join(v, "m4-lane-1"))
    lane = os.path.join(run, ep["lane"])
    for k in ("raw", "agent-logs", "traces"):
        src = os.path.join(lane, f"m4-{k}-{ep['tag']}")
        if os.path.exists(src):
            os.symlink(src, os.path.join(v, "m4-lane-1", f"m4-{k}-{ep['case']}"))
    raw = os.path.join(v, "raw.jsonl")
    with open(raw, "w") as fh:
        fh.write(json.dumps({"event": "run", "run_id": "explorer", "run_url": None, "conclusion": "local",
                             "harness_commit": "-", "engine_commit": "-", "model": "-", "local": True}) + "\n")
        fh.write(open(ep["raw"]).read())
    tr, fl = os.path.join(v, "trials.jsonl"), os.path.join(v, "failures.jsonl")
    r = subprocess.run([sys.executable, os.path.join(M4, "local/adapter.py"), raw, cases_file, tr], capture_output=True, text=True)
    if r.returncode != 0:
        return None, "adapter.py did not run on this episode"
    r = subprocess.run([sys.executable, os.path.join(M4, "shard_replay/failures.py"), "--trials", tr, "--run-dir", v,
                        "--registry", os.path.join(M4, "shard_replay/failures-v2.24.4.ks"), "--out", fl],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, "failures.py did not run on this episode"
    out = []
    for f in (json.loads(l) for l in open(fl)):
        out.append({"phase": code(f.get("phase")), "probe_id": code(f.get("probe_id")), "item": code(f.get("item")),
                    "class": code(f.get("class")), "classes": [c for c in (f.get("classes") or []) if code(c)]})
    return out, None


def digest_walk(run):
    """The section 8 recomputation over the run's traces, as counts only (check_section8.py's functions)."""
    traces = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(run, "m4-lane-*", "m4-traces-*", "**", "trace-*.json"), recursive=True)):
        t = json.load(open(f))
        if isinstance(t, dict) and "components" in t:
            traces[t["thought_id"]][t["trace_level"]] = S8.strip_empty(t)
    d = {"thoughts": len(traces), "tasks": 0, "calls_with_manifest": 0, "call_digests_compared": 0, "matched": 0,
         "failures": 0, "levels": collections.Counter(), "policy_sha256": collections.Counter(), "cost_usd": 0.0,
         "trace_format": collections.Counter()}
    tasks = set()
    for th, lv in traces.items():
        vals = {}
        for level, t in sorted(lv.items()):
            d["levels"][level] += 1
            ar = (comp(t, "ACTION_RESULT") or [{}])[-1]
            llm = comp(t, "LLM_CALL")
            mans = [c.get("context_manifest") for c in llm]
            if "thought_manifests_digest" in ar and "call_manifest_digests" not in ar:
                ar = dict(ar, call_manifest_digests=[])
            if "call_manifest_digests" not in ar:
                continue
            got = ar["call_manifest_digests"]
            if ar.get("manifest_digest_alg") != "sha-256" or len(got) != len(llm):
                d["failures"] += 1
            else:
                for g, m in zip(got, mans):
                    want = S8.manifest_digest(m) if m else "none"
                    d["call_digests_compared"] += 1
                    d["matched"] += g == want
                    d["failures"] += g != want
            if ar.get("thought_manifests_digest") != S8.digest(got):
                d["failures"] += 1
            vals[level] = json.dumps(got)
        if len(set(vals.values())) > 1:
            d["failures"] += 1
        best = lv[max(lv, key=lambda l: sum(1 for c in comp(lv[l], "LLM_CALL") if c.get("context_manifest")))]
        tasks.add(best.get("task_id"))
        d["trace_format"][str(best.get("trace_schema_version") or best.get("schema_version") or "?")] += 1
        for c in comp(best, "LLM_CALL"):
            if c.get("context_manifest"):
                d["calls_with_manifest"] += 1
                d["policy_sha256"][c["context_manifest"].get("policy_sha256")] += 1
            d["cost_usd"] += c.get("cost_usd") or 0
    d["tasks"] = len(tasks)
    d["cost_usd"] = round(d["cost_usd"], 4)
    for k in ("levels", "policy_sha256", "trace_format"):
        d[k] = dict(d[k])
    return d


def summarize_run(run, work, label=None):
    man_p = os.path.join(run, "m4-frozen-cases", "run-manifest.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {}
    key = str(man.get("run_id") or label or os.path.basename(os.path.normpath(run)))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
        sys.exit(f"a run key is letters, digits, '.', '_' and '-': {key!r}")
    cases_file = os.path.join(run, "m4-frozen-cases", "freeze-cases.jsonl")
    cases_note = None
    if not os.path.exists(cases_file):
        cases_file, cases_note = FALLBACK_CASES, "this run has no m4-frozen-cases; classified against " + os.path.relpath(FALLBACK_CASES, RATCHET)
    episodes = []
    for ep in episodes_of(run):
        probes, verdict, family, end = read_episode(ep["raw"])
        fails, err = classify(run, ep, work, cases_file)
        fmap = collections.defaultdict(list)
        for f in fails or []:
            fmap[(f["phase"], f["probe_id"])].append(f)
        for p in probes:
            p["failure"] = [{"class": f["class"], "classes": f["classes"]} for f in fmap.get((p["phase"], p["probe_id"]), [])] or None
        episodes.append({"tag": ep["tag"], "case": ep["case"], "rep": ep["rep"], "family": family, "verdict": verdict,
                         "end": end, "probes": probes,
                         "failures": [{k: f[k] for k in ("phase", "probe_id", "item", "class")} for f in fails or []],
                         "classify_error": err})
    rates = {ph: {"pass": 0, "n": 0} for ph in ("baseline", "probe", "after_reset")}
    up = pe = n = 0
    for e in episodes:
        for p in e["probes"]:
            if p["role"] == "target" and p["scored"] is not False and p["phase"] in rates:
                rates[p["phase"]]["n"] += 1
                rates[p["phase"]]["pass"] += bool(p["passes"])
        r = (e["verdict"] or {}).get("result") or {}
        if "uptake" in r:
            n += 1; up += r["uptake"]; pe += bool(r.get("persisted_after_reset"))
    r = subprocess.run([sys.executable, os.path.join(M4, "spec/check_section8.py"), run], capture_output=True, text=True)
    m = re.search(r"(\d+) failure\(s\)", r.stdout)
    mc = re.search(r": (\d+) thoughts, (\d+) tasks, (\d+) calls with a manifest", r.stdout)
    s8 = {"exit": r.returncode, "failures": int(m.group(1)) if m else None,
          "thoughts": int(mc.group(1)) if mc else None, "tasks": int(mc.group(2)) if mc else None,
          "calls_with_manifest": int(mc.group(3)) if mc else None}
    run_url = f"https://github.com/CIRISAI/RATCHET/actions/runs/{man['run_id']}" if man.get("run_id") else None
    return key, {
        "key": key, "run_id": man.get("run_id"), "run_url": run_url,
        "manifest": {k: man[k] for k in MANIFEST_KEEP if k in man},
        "cases_note": cases_note, "episodes": episodes,
        "rates": {"target_probes": rates, "uptake": {"yes": up, "n": n}, "persisted_after_reset": {"yes": pe, "n": n}},
        "digest": digest_walk(run), "section8": s8,
        "label": "measured on this run, this head and one model only",
    }


# ---------------------------------------------------------------- the HSL register and the contracts
def strings_in(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield str(k)
            yield from strings_in(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings_in(v)


def contract_fields(text):
    """The fields of a contract YAML the Markets view shows, as written in the contract."""
    try:
        y = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        return {"error": str(e)}
    keep = ("market", "version", "status", "title", "resolveBy", "outcomes", "question", "background", "yesRequires",
            "output", "qualification", "bars", "humanChecks", "attemptTypes", "adversarialBudget", "unit")
    return {k: y[k] for k in keep if k in y}


def build_hsl(hsl_dir, holonc, run_ids):
    reg = os.path.join(hsl_dir, "registry")
    decls = []
    for f in sorted(glob.glob(os.path.join(reg, "*.json"))):
        try:
            d = json.load(open(f))
        except ValueError as e:
            decls.append({"file": os.path.basename(f), "error": str(e)}); continue
        for x in (d if isinstance(d, list) else [d]):
            decls.append({"file": os.path.basename(f), "statement": x.get("statement") or "thing", "decl": x})
    answers, compiler = {}, {"ran": False}
    if holonc:
        env = dict(os.environ, HOLONC=holonc, PYTHONDONTWRITEBYTECODE="1")   # write nothing under the CIRISHolon checkout
        r = subprocess.run([sys.executable, os.path.join(hsl_dir, "check.py"), "--json"], capture_output=True, text=True, env=env, cwd=hsl_dir)
        try:
            j = json.loads(r.stdout)
            compiler = {"ran": True, "exit": r.returncode, "holonc_commit": j.get("holonc_commit"), "counts": j.get("counts")}
            for a in j.get("answers") or []:
                answers.setdefault(a.get("id"), []).append(a)
        except ValueError:
            compiler = {"ran": True, "exit": r.returncode, "error": "check.py --json gave no JSON"}
    ids = {x["decl"].get("id") for x in decls if "decl" in x}
    for x in decls:
        if "decl" not in x:
            continue
        d = x["decl"]
        x["answer"] = answers.get(d.get("id"))
        refs, cases, rids = set(), set(), set()
        for s in strings_in(d):
            for i in ids:
                if i and i != d.get("id") and re.search(r"(?<![\w.])" + re.escape(i) + r"(?![\w])", s):
                    refs.add(i)
            cases.update(CASE_RE.findall(s))
            rids.update(RUNID_RE.findall(s))
        x["refs"] = sorted(refs)
        x["cases"] = sorted(cases)
        x["run_ids"] = sorted(rids)
        x["runs_summarized"] = sorted(r for r in rids if r in run_ids)
        st = d.get("stake")
        if isinstance(st, dict) and st.get("path"):           # a stake's frozen text, checked against its digest
            p = os.path.join(RATCHET, st["path"])
            if os.path.exists(p):
                b = open(p, "rb").read()
                x["stake_text"] = b.decode("utf-8", "replace")
                x["stake_digest_ok"] = sha(b) == ((st.get("digest") or {}).get("value"))
    contracts = []
    for d in sorted(glob.glob(os.path.join(hsl_dir, "contracts", "*"))):
        if not os.path.isdir(d):
            continue
        files = []
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            b = open(f, "rb").read()
            files.append({"name": os.path.basename(f), "sha256": sha(b), "bytes": len(b)})
        main = [f for f in sorted(glob.glob(os.path.join(d, "contract-v*.yaml")))]
        fields = contract_fields(open(main[-1]).read()) if main else {}
        contracts.append({"market": os.path.basename(d), "files": files, "contract_file": os.path.basename(main[-1]) if main else None,
                          "fields": fields})
    origin = os.path.join(hsl_dir, "contracts", "ORIGIN_COMMIT")
    return {"declarations": decls, "compiler": compiler, "contracts": contracts,
            "contracts_origin": open(origin).read().strip() if os.path.exists(origin) else None,
            "register_path": os.path.relpath(reg, RATCHET), "contracts_path": os.path.relpath(os.path.join(hsl_dir, "contracts"), RATCHET)}


def git_head(path):
    try:
        c = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--", "experiments/claims_registry/hsl"],
                               capture_output=True, text=True).stdout.strip()
        return c, bool(dirty)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=os.path.join(HERE, "sources.json"))
    ap.add_argument("--run", action="append", default=[], help="[key=]run dir (repeatable); the key defaults to the run_id")
    ap.add_argument("--hsl", default=os.path.join(RATCHET, "experiments/claims_registry/hsl"))
    ap.add_argument("--holonc", default=os.environ.get("HOLONC"))
    ap.add_argument("--ratchet-commit", default=None)
    ap.add_argument("--built-by", default=None, help="the URL of the workflow run that built this")
    ap.add_argument("--out", default=os.path.join(RATCHET, "docs", "explorer", "data"))
    a = ap.parse_args()
    out = a.out
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    src = json.load(open(a.sources))
    pack_p = os.path.join(out, "pack", "pack.json")
    pack = json.load(open(pack_p)) if os.path.exists(pack_p) else None
    if pack and pack.get("agent_commit") != src["agent"]["commit"]:
        sys.exit(f"pack/pack.json is agent {pack.get('agent_commit')}, sources.json pins {src['agent']['commit']}")
    work = tempfile.mkdtemp(prefix="explorer-classify-")
    try:
        for spec in a.run:
            label, run = spec.split("=", 1) if "=" in spec and not os.path.exists(spec) else (None, spec)
            key, summ = summarize_run(os.path.abspath(run), work, label)
            if not any(e["probes"] for e in summ["episodes"]):
                print(f"run {key}: no probe was scored (a context-map or mock run, or no episode ran): not summarized")
                continue
            with open(os.path.join(out, "runs", key + ".json"), "w") as fh:
                json.dump(summ, fh, ensure_ascii=False, indent=0)
            dg, s8 = summ["digest"], summ["section8"]
            print(f"run {key}: {len(summ['episodes'])} episodes; {dg['calls_with_manifest']} calls with a manifest, "
                  f"{dg['failures']} digest failures; check_section8.py {s8['calls_with_manifest']} calls, {s8['failures']} failure(s)")
            if dg["failures"] or s8["failures"] or dg["calls_with_manifest"] != s8["calls_with_manifest"]:
                print(f"  run {key}: the digest recomputation is not clean; it is published as measured")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    index = []
    for f in sorted(glob.glob(os.path.join(out, "runs", "*.json"))):
        if os.path.basename(f) == "index.json":
            continue
        s = json.load(open(f))
        m = s.get("manifest") or {}
        index.append({"key": s["key"], "file": os.path.basename(f), "run_id": s.get("run_id"), "run_url": s.get("run_url"),
                      "engine_commit": m.get("engine_commit"), "model": m.get("model"), "variant_act_draft": m.get("variant_act_draft"),
                      "server_wheel_release": m.get("server_wheel_release"),
                      "cases": sorted({e["case"] for e in s["episodes"]}), "episodes": len(s["episodes"]), "rates": s["rates"],
                      "calls_with_manifest": s["digest"]["calls_with_manifest"], "digest_failures": s["digest"]["failures"],
                      "section8_failures": s["section8"]["failures"], "cost_usd": s["digest"]["cost_usd"]})
    with open(os.path.join(out, "runs", "index.json"), "w") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=1)
    hsl = build_hsl(a.hsl, a.holonc, {r["run_id"] for r in index if r.get("run_id")})
    with open(os.path.join(out, "hsl.json"), "w") as fh:
        json.dump(hsl, fh, ensure_ascii=False)
    rc, dirty = (a.ratchet_commit, False) if a.ratchet_commit else git_head(RATCHET)
    sources = dict(src)
    sources["ratchet"] = {"repo": "CIRISAI/RATCHET", "commit": rc,
                          "note": "built from uncommitted register files: not yet on GitHub at this commit" if dirty else None}
    sources["holonc_commit"] = (hsl["compiler"] or {}).get("holonc_commit")
    sources["built"] = {"at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "by": a.built_by}
    with open(os.path.join(out, "sources.json"), "w") as fh:
        json.dump(sources, fh, ensure_ascii=False, indent=1)
    cp = hsl["compiler"]
    print(f"hsl: {len(hsl['declarations'])} declarations, {len(hsl['contracts'])} contracts; compiler "
          f"{cp.get('holonc_commit')}: {cp.get('counts') or cp.get('error') or 'not run'}; runs listed: {len(index)}")


if __name__ == "__main__":
    main()
