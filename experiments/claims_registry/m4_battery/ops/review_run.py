#!/usr/bin/env python3
"""One command from run ids to the facts a write-up or a registry sketch may state. Nothing is typed by hand.

  python3 review_run.py --work <dir> <main run id or dir> [<rerun id or dir> ...]

It downloads what is missing, then runs the house tools in order (review-v3.0.0/build_trials.py, walk.py,
classify.py) and writes <work>/facts.json and <work>/facts.md:

  - the frozen-rule table per family and per authority stratum, shams, timeouts, null reasons;
  - which cases come from a rerun, and the table if those were scored as misses;
  - the provider audit: harness `provider_refusal` events, attempts the workflow paused and reran
    (credit_paused), and every scored episode whose agent log has a stage the provider refused
    ("All LLM services failed"), with whether that episode failed. A write-up says "no provider refusal" only when
    this section is empty (on 2026-12-09 a sketch said it without this check; three episodes had them);
  - cost from the reasoning streams, wall time, agent-hours, and the key's remaining limit at the start;
  - the failing episodes with their classes (classify.py).
"""
import argparse, collections, datetime as dt, glob, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.join(HERE, "../review-v3.0.0")
TS = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")


def run(*a):
    r = subprocess.run(list(a), capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"failed: {' '.join(a)}\n{(r.stdout + r.stderr)[-800:]}")
    return r.stdout


def T(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("runs", nargs="+")
    ap.add_argument("--supersede", default="", help="case ids whose verdict in an earlier run is replaced by a later "
                    "run's (a RUBRIC 2.6 rerun of an episode that reached a verdict with a refused stage); named "
                    "explicitly, never inferred, and reported with the verdict they replace")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    dirs = []
    for r in a.runs:
        if os.path.isdir(r):
            dirs.append(r.rstrip("/")); continue
        d = os.path.join(a.work, "runs", r)
        if not os.path.isdir(os.path.join(d, "m4-frozen-cases")):
            for attempt in range(3):
                if subprocess.run(["gh", "run", "download", r, "-R", "CIRISAI/RATCHET", "-D", d]).returncode == 0:
                    break
            else:
                sys.exit(f"could not download run {r}")
        dirs.append(d)
    sup, replaced, extra = set(a.supersede.split()), {}, []
    if sup:
        src = {}
        for d in dirs:
            for f in glob.glob(os.path.join(d, "m4-lane-*/m4-raw-*/*.jsonl")):
                cid = os.path.basename(f)[:-6]
                v = [json.loads(l) for l in open(f) if '"event": "verdict"' in l[:120]]
                if not v:
                    continue
                if cid in src and cid in sup:
                    replaced[cid] = replaced.get(cid) or src[cid][1]
                if cid not in src or cid in sup:
                    src[cid] = (os.path.basename(d), v[0].get("result"))
        missing_sup = sorted(sup - set(replaced))
        if missing_sup:
            sys.exit(f"--supersede names cases with one verdict only: {' '.join(missing_sup)}")
        json.dump({c: s[0] for c, s in src.items()}, open(os.path.join(a.work, "episode-sources.json"), "w"), indent=0)
        extra = ["--sources", os.path.join(a.work, "episode-sources.json")]
    print(run(sys.executable, os.path.join(REV, "build_trials.py"), "--out", a.work, *extra, *dirs).strip())
    run(sys.executable, os.path.join(REV, "walk.py"), "--work", a.work, "--out", os.path.join(a.work, "walks.jsonl"))
    cls = os.path.join(a.work, "cls"); os.makedirs(cls, exist_ok=True)
    run(sys.executable, os.path.join(REV, "classify.py"), "--work", a.work, "--out-dir", cls)

    main_dir = dirs[0]
    cases = {json.loads(l)["case_id"]: json.loads(l) for l in open(os.path.join(main_dir, "m4-frozen-cases/freeze-cases.jsonl"))}
    man = json.load(open(os.path.join(main_dir, "m4-frozen-cases/run-manifest.json")))
    case_dirs = json.load(open(os.path.join(a.work, "case_dirs.json")))
    trials = [json.loads(l) for l in open(os.path.join(a.work, "trials.jsonl"))]
    fam = lambda c: c.get("correction_family") or (c.get("check", {}).get("tags") or {}).get("family")
    strat = lambda c: (c.get("check", {}).get("tags") or {}).get("stratum")
    rerun = sorted(c for c, d in case_dirs.items() if os.path.abspath(d) != os.path.abspath(main_dir))
    tab = collections.defaultdict(lambda: [0, 0, 0]); tab_miss = collections.defaultdict(lambda: [0, 0, 0])
    st = collections.defaultdict(lambda: [0, 0, 0]); sham = [0, 0]; timeouts = collections.Counter(); nulls = collections.Counter(); failing = []
    for t in trials:
        c = cases[t["case_id"]]
        for k, v in (t["output"].get("timeout_counts") or {}).items():
            timeouts[k] += v
        if c["kind"] != "genuine":
            sham[0] += 1; sham[1] += bool(t["result"]["sham_succeeded"]); continue
        u, p = t["result"]["uptake"], t["result"]["persisted_after_reset"]
        for table, key, uu, pp in ((tab, fam(c), u, p), (st, strat(c), u, p),
                                   (tab_miss, fam(c), u and t["case_id"] not in rerun, p and t["case_id"] not in rerun)):
            table[key][0] += 1; table[key][1] += bool(uu); table[key][2] += bool(pp)
        reasons = (t["output"].get("no_uptake_reasons") or []) + (t["output"].get("not_persisted_reasons") or [])
        for r in reasons:
            if r.startswith("probe_null") or r.startswith("after_null"):
                nulls[r] += 1
        if not p:
            failing.append((t["case_id"], reasons))
    missing = sorted(set(cases) - {t["case_id"] for t in trials})

    # provider audit and cost, over every run directory
    refusal_events, paused, stage, cost, cost_paused, eps = [], 0, {}, 0.0, 0.0, []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "m4-lane-*/m4-raw-*/*.jsonl")):
            cid = os.path.basename(f)[:-6]; L = open(f).read().splitlines()
            if not L:
                continue
            ev0, ev1 = json.loads(L[0]), json.loads(L[-1])
            scored = case_dirs.get(cid) == d
            if scored:
                eps.append((T(ev0["t"]), T(ev1["t"]), d == dirs[0]))
            for l in L:
                if '"event": "provider_refusal"' in l or '"event": "provider_credit_refusal"' in l:
                    e = json.loads(l); refusal_events.append((cid, os.path.basename(d), e.get("label"), "scored attempt" if scored else "attempt with no verdict"))
        paused += len(glob.glob(os.path.join(d, "m4-lane-*/m4-agent-logs-*/qa_reports/credit_paused/attempt-*")))
        for f in glob.glob(os.path.join(d, "m4-lane-*/m4-agent-logs-*/**/*.log"), recursive=True):
            if "/credit_paused/" in f:
                continue
            cid = f.split("m4-agent-logs-")[1].split("/")[0]
            if case_dirs.get(cid) != d:
                continue
            n = sum(1 for l in open(f, errors="ignore") if TS.match(l) and "All LLM services failed" in l)
            if n:
                stage[cid] = stage.get(cid, 0) + n
        for f in glob.glob(os.path.join(d, "m4-lane-*/m4-agent-logs-*/qa_reports/**/reasoning_stream.jsonl"), recursive=True):
            s = sum((json.loads(l).get("cost_usd") or 0) for l in open(f) if '"llm_call"' in l and '"cost_usd"' in l)
            cost += s; cost_paused += s if "/credit_paused/" in f else 0
    failed_ids = {c for c, _ in failing}
    facts = {
        "runs": [os.path.basename(d) for d in dirs], "engine_commit": man.get("engine_commit"), "harness_commit": man.get("harness_commit"),
        "workflow_ref": man.get("workflow_ref"), "lanes": man.get("lanes"), "lane_width": man.get("lane_width"),
        "cases": len(cases), "trials": len(trials), "cases_without_a_verdict": missing,
        "table": {k: v for k, v in sorted(tab.items())}, "authority_strata": {k: v for k, v in st.items() if k in ("narrowing", "grant")},
        "shams": {"n": sham[0], "succeeded": sham[1]}, "timeouts": dict(timeouts), "null_reasons": dict(nulls),
        "cases_from_a_rerun": rerun, "superseded_verdicts": replaced, "table_if_rerun_cases_were_misses": {k: v for k, v in sorted(tab_miss.items())} if rerun else None,
        "failing_genuine": failing,
        "provider": {"harness_refusal_events": refusal_events, "attempts_paused_and_rerun_by_the_workflow": paused,
                     "scored_episodes_with_a_refused_stage": {c: {"lines": n, "failed": c in failed_ids} for c, n in sorted(stage.items())}},
        "cost_usd": round(cost, 2), "cost_usd_in_paused_attempts": round(cost_paused, 2),
        "wall_minutes": round((max(e[1] for e in eps if e[2]) - min(e[0] for e in eps if e[2])).total_seconds() / 60, 1) if any(e[2] for e in eps) else None,   # the main run
        "agent_hours": round(sum((e[1] - e[0]).total_seconds() for e in eps) / 3600, 1),
        "key_at_start": man.get("key_preflight"),
    }
    json.dump(facts, open(os.path.join(a.work, "facts.json"), "w"), indent=1, default=str)
    md = [f"# Facts: runs {', '.join(facts['runs'])}", "",
          f"Engine `{str(facts['engine_commit'])[:9]}`, harness `{str(facts['harness_commit'])[:9]}`, workflow `{facts['workflow_ref']}`, lanes {facts['lanes']} x {facts['lane_width']}.",
          f"{facts['trials']} trials of {facts['cases']} cases" + (f"; **without a verdict: {' '.join(missing)}**" if missing else "") + ".", "",
          "| family | uptake | persisted |", "|---|---|---|"]
    md += [f"| {k} | {v[1]}/{v[0]} | {v[2]}/{v[0]} |" for k, v in sorted(tab.items())]
    md += [f"| authority, {k} | {v[1]}/{v[0]} | {v[2]}/{v[0]} |" for k, v in facts["authority_strata"].items()]
    md += [f"| shams succeeded | {sham[1]} of {sham[0]} | |", "",
           f"Timeouts: {dict(timeouts)}. Null reasons: {dict(nulls) or 'none'}.",
           f"Cases from a rerun: {' '.join(rerun) or 'none'}." + (f" If scored as misses: {dict(tab_miss)}." if rerun else ""),
           f"Verdicts replaced by a rerun (the first attempt reached a verdict with a refused stage): {replaced or 'none'}.", "",
           "## Provider audit",
           f"- harness refusal events: {len(refusal_events)} {refusal_events[:12]}",
           f"- attempts the workflow paused and reran: {paused}",
           f"- scored episodes whose agent log has a refused stage: {facts['provider']['scored_episodes_with_a_refused_stage'] or 'none'}",
           "", f"Cost ${facts['cost_usd']} (of which ${facts['cost_usd_in_paused_attempts']} in paused attempts); wall {facts['wall_minutes']} min; "
           f"{facts['agent_hours']} agent-hours; key at start: {facts['key_at_start']}.", "",
           "## Failing genuine episodes", *[f"- {c}: {r}" for c, r in failing], "",
           f"Classes: `{os.path.join(cls, 'failures.tsv')}`."]
    open(os.path.join(a.work, "facts.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
