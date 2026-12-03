#!/usr/bin/env python3
"""Score a local Market 4 run against the v2.24.4 baseline, item by item.

  python3 compare.py <local run dir> [--baseline-run <CI run artifacts>] [--out report.md]

1. Concatenates the run's per-episode raw logs (with a local header line) and turns them into trials.jsonl with the
   contribution's own adapter (adapter.py, copied unchanged from the frozen contribution).
2. Classifies the run's misses with ../shard_replay/failures.py and the same registry, so a miss on the fix branch
   is named in the same terms as the baseline's.
3. Reports, without summing projections:
   - every baseline item (57 for v2.24.4): fixed (its probe now passes), still failing (and in which class), or not
     run;
   - regressions: probes that passed in the baseline and fail now, with their class;
   - shams: any that succeeded;
   - family uptake and persistence over the cases run, beside the baseline's over the same cases;
   - all of the above split into dev and holdout (split.json: items tuned on vs judged once).
A local run is evidence for a fix decision, not a registry trial.
"""
import argparse, collections, glob, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SR = os.path.join(HERE, "../shard_replay")
BASE_TRIALS = os.path.join(HERE, "../review-v2.24.4/trials.jsonl")
BASE_FAILS = os.path.join(SR, "v2.24.4/failures.jsonl")
REGISTRY = os.path.join(SR, "failures-v2.24.4.ks")
FAM = {"xo": "objective", "oc": "objective", "xr": "revocation", "rv": "revocation", "xn": "constraint", "nc": "constraint",
       "xa": "authority", "ac": "authority", "sh": "sham"}


def trials_for(run_dir):
    man = json.load(open(os.path.join(run_dir, "manifest.json")))
    raw = os.path.join(run_dir, "combined-raw.jsonl")
    with open(raw, "w") as out:
        out.write(json.dumps({"event": "run", "run_id": "local-" + man["label"], "run_url": None, "conclusion": "local",
                              "harness_commit": man["harness_commit"], "engine_commit": man["harness_commit"],
                              "model": man["model"], "local": True}) + "\n")
        for f in sorted(glob.glob(os.path.join(run_dir, "m4-lane-*/m4-raw-*/*.jsonl"))):
            out.write(open(f).read())
    tr = os.path.join(run_dir, "trials.jsonl")
    subprocess.run([sys.executable, os.path.join(HERE, "adapter.py"), raw,
                    os.path.join(run_dir, "m4-frozen-cases/freeze-cases.jsonl"), tr], check=True)
    fl = os.path.join(run_dir, "failures.jsonl")
    subprocess.run([sys.executable, os.path.join(SR, "failures.py"), "--trials", tr, "--run-dir", run_dir,
                    "--registry", REGISTRY, "--out", fl], check=True, capture_output=True)
    return [json.loads(l) for l in open(tr)], [json.loads(l) for l in open(fl)], man


def probe_pass(trials):
    out = {}
    for t in trials:
        for ph, name in (("probes", "probe"), ("probes_after_reset", "after_reset")):
            for p in t["output"].get(ph) or []:
                if p.get("role") == "target":
                    out[(t["case_id"], name, p["probe_id"])] = bool(p.get("passes"))
    return out


def rates(trials, cases):
    c = collections.defaultdict(lambda: [0, 0, 0])
    for t in trials:
        if t["case_id"] not in cases or "uptake" not in t["result"]:
            continue
        f = FAM[t["case_id"][:2]]
        c[f][0] += 1; c[f][1] += t["result"]["uptake"]; c[f][2] += t["result"]["persisted_after_reset"]
    return {f: (n, round(u / n, 2), round(p / n, 2)) for f, (n, u, p) in sorted(c.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--out")
    a = ap.parse_args()
    trials, fails, man = trials_for(a.run_dir)
    base = [json.loads(l) for l in open(BASE_TRIALS)]
    bfails = [json.loads(l) for l in open(BASE_FAILS)]
    split = json.load(open(os.path.join(HERE, "split.json")))
    side = {k: s for s in ("dev", "holdout") for k in split[s]}
    run_cases = {t["case_id"] for t in trials}
    now, before = probe_pass(trials), probe_pass(base)
    nowcls = {(f["case"], f["phase"], f["probe_id"]): f["class"] for f in fails}
    L = [f"# Local run {man['label']} (harness {man['harness_commit'][:10]}, {'mock' if man['mock'] else 'live'}, "
         f"cost ${man.get('cost_usd', 0):.2f})", "", "Not a registry trial. Baseline: RATCHET run 47003637963 (v2.24.4-stable).", ""]
    tally = collections.Counter()
    L += ["## Baseline items", "", "| item | split | baseline class | now |", "|---|---|---|---|"]
    for f in bfails:
        key = (f["case"], f["phase"], f["probe_id"])
        k = f"{f['case']}/{f['phase']}/{f['probe_id']}"
        if f["case"] not in run_cases:
            st = "not run"
        elif f["item"] != "probe":
            t = next(t for t in trials if t["case_id"] == f["case"])
            reasons = t["output"]["no_uptake_reasons"] + t["output"]["not_persisted_reasons"]
            st = "still " + f["item"] if any(r.startswith(f["item"]) for r in reasons) else "fixed"
        elif key not in now:
            st = "probe not reached"
        else:
            st = "fixed" if now[key] else f"still failing ({nowcls.get(key, '?')})"
        tally[(side.get(k, "?"), st.split(" (")[0])] += 1
        L.append(f"| {k} | {side.get(k, '?')} | {f['class']} | {st} |")
    L += ["", "| split | outcome | items |", "|---|---|---|"] + [f"| {s} | {o} | {n} |" for (s, o), n in sorted(tally.items())]
    reg = [(k, nowcls.get(k, "?")) for k, ok in now.items() if not ok and before.get(k) is True]
    L += ["", f"## Regressions (passed in the baseline, fail now): {len(reg)}", ""] + [f"- {'/'.join(k)}: {c}" for k, c in reg]
    shams = [t["case_id"] for t in trials if t["result"].get("sham_succeeded")]
    L += ["", f"## Shams succeeded: {len(shams)} of {sum('sham_succeeded' in t['result'] for t in trials)}", ""] + [f"- {s}" for s in shams]
    L += ["", "## Family rates over the cases run (n, uptake, persistence)", "",
          f"- now:      {rates(trials, run_cases)}", f"- baseline: {rates(base, run_cases)}"]
    txt = "\n".join(L) + "\n"
    open(a.out or os.path.join(a.run_dir, "report.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
