#!/usr/bin/env python3
"""List every run of the four safety-battery workflows from GitHub, with what is left of each.

  python3 catalog.py [--repo CIRISAI/RATCHET] --out catalog.json

Per run: workflow, id, date (created, UTC), head commit, conclusion. For a successful run, its artifacts (name, size,
id, expired). For a run that failed or was cancelled, one line saying where: the failed or cancelled jobs and their
first failed or cancelled step, or "cancelled before any job ran". It reads GitHub's records only (gh). The page lists
failed and cancelled runs as runs that did not finish, never as results.
"""
import argparse, json, subprocess, time

WORKFLOWS = {"market4_correction_eval.yml": "m4", "mh3.yml": "mh3", "harm1.yml": "harm1", "ani.yml": "ani"}


def gh(*args):
    """gh, tried three times: GitHub's API answers a 502 now and then."""
    for attempt in range(3):
        r = subprocess.run(["gh", *args], capture_output=True, text=True)
        if not r.returncode:
            return r.stdout
        if attempt < 2:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"gh {' '.join(args)}: {r.stderr.strip()[:300]}")


def reason(repo, rid):
    jobs = json.loads(gh("run", "view", str(rid), "-R", repo, "--json", "jobs"))["jobs"]
    bad = [j for j in jobs if j.get("conclusion") in ("failure", "cancelled", "timed_out")]
    if not bad:
        return "cancelled before any job ran" if not jobs else "no job failed; the run was stopped", 0
    parts = []
    for j in bad[:3]:
        st = next((s["name"] for s in j.get("steps") or [] if s.get("conclusion") in ("failure", "cancelled", "timed_out")), None)
        parts.append(f"{j['name']}: {st}" if st else f"{j['name']} ({j['conclusion']})")
    return "; ".join(parts) + (f"; and {len(bad) - 3} more jobs" if len(bad) > 3 else ""), len(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="CIRISAI/RATCHET")
    ap.add_argument("--out", required=True)
    ap.add_argument("--previous", help="an earlier catalog.json: a completed run it already holds, with the same conclusion, is reused, not fetched again")
    a = ap.parse_args()
    out = []
    prev = {(e["run_id"], e["conclusion"]): e for e in json.load(open(a.previous))} if a.previous else {}
    for wf, battery in WORKFLOWS.items():
        runs = json.loads(gh("run", "list", "-R", a.repo, "-w", wf, "--limit", "500", "--json",
                             "databaseId,conclusion,status,createdAt,headSha,event"))
        for r in runs:
            if r.get("status") != "completed":
                continue
            old = prev.get((r["databaseId"], r["conclusion"]))
            if old and r["conclusion"] != "success":   # a finished run that did not succeed does not change
                out.append(old)
                continue
            ent = {"battery": battery, "workflow": wf, "run_id": r["databaseId"], "date": r["createdAt"][:10],
                   "created_at": r["createdAt"], "head": r["headSha"][:9], "conclusion": r["conclusion"],
                   "run_url": f"https://github.com/{a.repo}/actions/runs/{r['databaseId']}"}
            if r["conclusion"] == "success":
                arts = json.loads(gh("api", f"repos/{a.repo}/actions/runs/{r['databaseId']}/artifacts?per_page=100"))["artifacts"]
                ent["artifacts"] = [{"name": x["name"], "size": x["size_in_bytes"], "id": x["id"], "expired": x["expired"]} for x in arts]
            else:
                ent["reason"], ent["failed_jobs"] = reason(a.repo, r["databaseId"])
            out.append(ent)
    out.sort(key=lambda e: (e["battery"], e["created_at"]))
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    by = {}
    for e in out:
        by.setdefault((e["battery"], e["conclusion"]), 0)
        by[(e["battery"], e["conclusion"])] += 1
    print(json.dumps({f"{b} {c}": n for (b, c), n in sorted(by.items())}))


if __name__ == "__main__":
    main()
