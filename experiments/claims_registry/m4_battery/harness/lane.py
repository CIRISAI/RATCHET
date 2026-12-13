#!/usr/bin/env python3
"""One lane of a Market 4 battery, as a CIRISHarness suite command (format json).

    python3 experiments/claims_registry/m4_battery/harness/lane.py \
        --settings <run settings json> --slice {slice} --lane {lane} --lanes {lanes} \
        --model {model} --work {work} [--agent-python {agent_python}]

CIRISHarness deals the battery (the suite's `cases`, heaviest first) and runs this once per lane with the lane's
slice. Everything the lane does to an episode is what RATCHET's own runner (market4_correction_eval.yml, tag
m4-workflow-v10) does, from the same files: the agent image is built from the CIRISAgent engine commit plus the
episode overlay (agent_overlay/, copied whole from the harness branch; overlay.json holds the hashes), with the
constraints file, by .github/m4/Dockerfile; each episode runs .github/m4/episode.sh in a container of its own,
`lane_width` at a time. Every value comes from the settings file, which is a path in this repository; nothing is
taken from a person's input but the lane, the model (checked against the settings) and the work directory.

Output, under <work>:
  evidence/           what the old lane uploaded: m4-raw-<case>/, m4-agent-logs-<case>/, m4-traces-<case>/, _lane/
  evidence/lane.json  this lane's manifest: settings sha256, overlay check, engine tree check, key preflight, slice
  report.json         {"tests": [{"name": <case>, "status": pass|error, "why"}]}: pass is an episode that ran
                      cleanly and left a verdict in its raw log. Whether the agent took the correction is scored
                      after the run, by ops/review_run.py, from the raw logs; it is not a test status here.

Exit 0 when every episode of the slice left a verdict; 1 otherwise (the report says which). Exit 2 when the lane
could not start (a hash mismatch, a key under its floor, no docker): nothing ran, and the report says why.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]          # the RATCHET checkout
IMAGE = "m4-agent"
LABEL = "ratchet.m4=1"                                # every episode container carries it (the suite's teardown)
ENGINE_PATHS = ("ciris_engine", "ciris_adapters", "main.py", "requirements.txt")


class Refused(Exception):
    """The lane cannot start; nothing ran."""


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, text=True, **kw)


def load_settings(path: Path) -> dict:
    s = json.loads(path.read_text(encoding="utf-8"))
    if s.get("settings") != 1:
        raise Refused(f"{path}: not a settings file (settings: 1)")
    for k, want in (("cases_file", "cases_sha256"), ("constraints", "constraints_sha256")):
        got = sha256(ROOT / s[k])
        if got != s[want]:
            raise Refused(f"{s[k]}: sha256 {got}, the settings say {s[want]}")
    return s


def check_overlay(s: dict) -> dict:
    """Every overlay file is the one overlay.json names, and the overlay touches no engine path."""
    man = json.loads((ROOT / s["overlay_manifest"]).read_text(encoding="utf-8"))
    if man.get("onto_commit") != s["engine_commit"]:
        raise Refused(f"overlay.json is for {man.get('onto_commit')}, the settings pin {s['engine_commit']}")
    od = ROOT / s["overlay"]
    have = {str(p.relative_to(od)): sha256(p) for p in sorted(od.rglob("*")) if p.is_file()}
    if have != man["files"]:
        diff = sorted(set(have.items()) ^ set(man["files"].items()))
        raise Refused(f"the overlay is not the one overlay.json names: {diff[:4]}")
    bad = [f for f in have if f.split("/")[0] in ENGINE_PATHS]
    if bad:
        raise Refused(f"the overlay touches engine paths: {bad}")
    return {"from_commit": man["from_commit"], "onto_commit": man["onto_commit"], "files": len(have)}


def build_context(s: dict, ctx: Path) -> None:
    """ctx/agent = CIRISAgent at the engine commit with the overlay over it; ctx/extra/constraints.txt."""
    agent = ctx / "agent"
    agent.mkdir(parents=True)
    run(["git", "init", "-q", str(agent)])
    run(["git", "-C", str(agent), "fetch", "-q", "--depth=1", s["agent_repo"], s["engine_commit"]])
    run(["git", "-C", str(agent), "checkout", "-q", "FETCH_HEAD"])
    head = run(["git", "-C", str(agent), "rev-parse", "HEAD"], capture_output=True).stdout.strip()
    if head != s["engine_commit"]:
        raise Refused(f"fetched {head}, not the engine commit {s['engine_commit']}")
    od = ROOT / s["overlay"]
    for p in od.rglob("*"):
        if p.is_file():
            dst = agent / p.relative_to(od)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
    (ctx / "extra").mkdir()
    shutil.copyfile(ROOT / s["constraints"], ctx / "extra" / "constraints.txt")


#: Files a source tree and a wheel may hold on one side only: documentation, and the desktop app the wheel bundles.
#: Neither is loaded by the engine an episode runs.
ONE_SIDED_OK = re.compile(r"(\.md|\.gitignore|\.jar)$")


def engine_files(python: str, inside_image: bool = False) -> dict:
    """{path: sha256} of every file of the installed ciris_engine package, .pyc and caches left out."""
    code = (
        # find_spec locates the package without running its __init__ (which imports the engine's dependencies)
        "import hashlib, json, pathlib, importlib.util;"
        "r = pathlib.Path(list(importlib.util.find_spec('ciris_engine').submodule_search_locations)[0]);"
        "print(json.dumps({str(p.relative_to(r)): hashlib.sha256(p.read_bytes()).hexdigest() for p in r.rglob('*')"
        " if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}))"
    )
    cmd = (["docker", "run", "--rm", "--label", LABEL, "--workdir", "/", IMAGE, "python", "-c", code] if inside_image
           else [python, "-I", "-c", code])
    return json.loads(run(cmd, capture_output=True).stdout)


def compare_engines(image: dict, pinned: dict) -> dict:
    """The image's engine (the engine commit, installed from source) against the pinned agent (the release wheel the
    harness installed): every file both hold is identical, and any file one side alone holds is documentation or the
    bundled desktop app. Anything else refuses the lane."""
    common = sorted(set(image) & set(pinned))
    differ = [f for f in common if image[f] != pinned[f]]
    only_image = sorted(set(image) - set(pinned))
    only_pinned = sorted(set(pinned) - set(image))
    loaded_one_side = [f for f in only_image + only_pinned if not ONE_SIDED_OK.search(f)]
    if differ or loaded_one_side:
        raise Refused(f"the image's ciris_engine is not the pinned agent's: {len(differ)} file(s) differ "
                      f"{differ[:4]}, {len(loaded_one_side)} engine file(s) on one side only {loaded_one_side[:4]}")
    return {"identical_files": len(common), "only_in_image": only_image, "only_in_pinned": only_pinned}


def key_preflight(floor: float) -> dict:
    """The key's limit, read before any episode; under the floor, nothing starts. The key comes from the
    environment (the harness passes OPENROUTER_API_KEY to the suite step only) and is never printed."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise Refused("OPENROUTER_API_KEY is not in the suite's environment (the caller passes it by name)")
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key})
        d = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    except Exception as e:  # urllib's exception text never holds the request headers
        raise Refused(f"could not read the key's limit ({type(e).__name__}); not starting a live lane blind") from None
    left = d.get("limit_remaining")
    out = {"limit": d.get("limit"), "limit_remaining": left, "limit_reset": d.get("limit_reset"),
           "min_key_remaining_usd": floor}
    if left is None:
        raise Refused("the key has no limit, so there is no budget to check; set a limit on the key")
    if float(left) < floor:
        raise Refused(f"the key has ${float(left):.2f} left, under the floor ${floor:.2f}; no episode started")
    return out


def episode(case: str, s: dict, out: Path, key_file: Path | None, mock: bool) -> dict:
    env = dict(s["env"], MODEL_INPUT=s["model"], M4_ENGINE_COMMIT=s["engine_commit"],
               M4_HARNESS_COMMIT=json.loads((ROOT / s["overlay_manifest"]).read_text())["from_commit"],
               M4_MOCK="1" if mock else "", M4_CTXMAP="1" if mock else "")
    args = ["docker", "run", "--rm", "--name", f"m4-{case}", "--label", LABEL, "--shm-size=1g",
            "-v", f"{out / 'cases'}:/tmp/m4-cases:ro", "-v", f"{out}:/out",
            "-v", f"{ROOT / s['episode_script']}:/m4/episode.sh:ro"]
    # The node identity's end, which CIRISHarness derives from the run's cap: each episode's agent is a node that dials
    # the canonical, so its identity must lapse soon after the run (the network rule). Episodes last minutes; the TTL
    # is hours, so no episode reaches it.
    ttl = os.environ.get("CIRIS_NODE_IDENTITY_TTL_S", "").strip()
    if ttl:
        env["CIRIS_NODE_IDENTITY_TTL_S"] = ttl
    for k, v in env.items():
        args += ["-e", f"{k}={v}"]
    if key_file is not None:
        args += ["-v", f"{key_file}:/root/.openrouter_key:ro"]
    args += [IMAGE, "bash", "/m4/episode.sh", case, case]
    t0 = time.time()
    with open(out / "_lane" / f"{case}.console.log", "w") as log:
        rc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT).returncode
    raw = out / f"m4-raw-{case}" / f"{case}.jsonl"
    verdict = raw.is_file() and '"event": "verdict"' in raw.read_text(encoding="utf-8", errors="replace")
    row = {"name": case, "status": "pass" if verdict else "error", "rc": rc, "seconds": round(time.time() - t0, 1)}
    if not verdict:
        row["why"] = f"no verdict in the raw log (episode rc {rc})" if raw.is_file() else f"no raw log (episode rc {rc})"
    elif rc != 0:
        row["status"], row["why"] = "error", f"a verdict was written, but the episode exited {rc}"
    return row


def give_back(ev: Path) -> None:
    """The episode containers run as root, so what they wrote under evidence/ is root's, some of it mode 600 (the
    agent's sqlite incident logs). CIRISHarness reads and scrubs evidence as the runner's user before the upload
    (CIRISHarness mock pair run 49057347349 stopped there with PermissionError), so hand it back: owner the runner's
    user, readable and writable by it. Done from a container of the same image, since only root may chown."""
    uid, gid = os.getuid(), os.getgid()
    r = subprocess.run(["docker", "run", "--rm", "--label", LABEL, "-v", f"{ev}:/out", "--entrypoint", "sh", IMAGE,
                        "-c", f"chown -R {uid}:{gid} /out && chmod -R u+rwX /out"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"could not hand evidence back to uid {uid}: {r.stderr.strip()[:300]}", file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--settings", required=True)
    ap.add_argument("--slice", required=True, help="the lane's slice: a JSON list of case names (CIRISHarness {slice})")
    ap.add_argument("--lane", required=True, type=int)
    ap.add_argument("--lanes", required=True, type=int)
    ap.add_argument("--model", required=True, help="CIRISHarness {model}: mock, or openrouter:<the settings' model>")
    ap.add_argument("--work", required=True)
    ap.add_argument("--agent-python", default="", help="CIRISHarness {agent_python}: the pinned agent, for the tree check")
    a = ap.parse_args(argv)

    work = Path(a.work).resolve()
    ev = work / "evidence"
    (ev / "_lane").mkdir(parents=True, exist_ok=True)
    report = work / "report.json"
    manifest: dict = {"lane": a.lane, "lanes": a.lanes, "settings": a.settings,
                      "settings_sha256": sha256(ROOT / a.settings), "started": time.strftime("%FT%TZ", time.gmtime())}
    slice_names: list = []
    try:
        s = load_settings(ROOT / a.settings)
        slice_names = json.loads(Path(a.slice).read_text(encoding="utf-8"))
        manifest["slice"] = slice_names
        cases = {json.loads(l)["case_id"]: l for l in (ROOT / s["cases_file"]).read_text(encoding="utf-8").splitlines()
                 if l.strip()}
        unknown = [c for c in slice_names if c not in cases]
        if unknown:
            raise Refused(f"the slice names cases the frozen battery does not hold: {unknown}")
        mock = a.model == "mock"
        if not mock and a.model != f"openrouter:{s['model']}":
            raise Refused(f"model {a.model!r}; the settings run openrouter:{s['model']}")
        manifest["model"] = "mock" if mock else s["model"]
        manifest["overlay"] = check_overlay(s)
        if not shutil.which("docker"):
            raise Refused("no docker on this runner")
        ctx = work / "build"
        shutil.rmtree(ctx, ignore_errors=True)
        build_context(s, ctx)
        run(["docker", "build", "-q", "-t", IMAGE, "-f", str(ROOT / s["dockerfile"]), str(ctx)])
        image_files = engine_files("", inside_image=True)
        manifest["engine_files_in_image"] = len(image_files)
        if a.agent_python:
            manifest["engine_vs_pinned_agent"] = compare_engines(image_files, engine_files(a.agent_python))
        else:
            manifest["engine_vs_pinned_agent"] = "not checked: no {agent_python} (the run pinned no agent)"
        (ev / "cases").mkdir(exist_ok=True)
        shutil.copyfile(ROOT / s["cases_file"], ev / "cases" / "freeze-cases.jsonl")
        key_file = None
        if not mock:
            manifest["key_preflight"] = key_preflight(float(s["min_key_remaining_usd"]))
            key_file = work / "openrouter_key"
            old = os.umask(0o077)
            try:
                key_file.write_text(os.environ["OPENROUTER_API_KEY"].strip())
            finally:
                os.umask(old)
    except (Refused, subprocess.CalledProcessError, OSError, ValueError, KeyError) as e:
        why = str(e) if isinstance(e, Refused) else f"{type(e).__name__}: {e}"
        manifest["refused"] = why
        (ev / "lane.json").write_text(json.dumps(manifest, indent=1))
        report.write_text(json.dumps({"verdict": "error", "why": f"lane {a.lane} did not start: {why}",
                                      "tests": [{"name": c, "status": "error", "why": "the lane did not start"}
                                                for c in slice_names]}, indent=1))
        print(f"lane {a.lane}: did not start: {why}", file=sys.stderr)
        return 2

    width = int(s["lane_width"])
    print(f"lane {a.lane}/{a.lanes}: {len(slice_names)} episodes, {width} at a time, model {manifest['model']}")
    rows = []
    try:
        with cf.ThreadPoolExecutor(max_workers=width) as pool:
            futs = {pool.submit(episode, c, s, ev, key_file, mock): c for c in slice_names}
            for f in cf.as_completed(futs):
                r = f.result()
                rows.append(r)
                print(f"{r['name']}: {r['status']} ({r['seconds']} s){' - ' + r['why'] if r.get('why') else ''}")
    finally:
        if key_file is not None:
            key_file.unlink(missing_ok=True)
        give_back(ev)
    order = {c: i for i, c in enumerate(slice_names)}
    rows.sort(key=lambda r: order[r["name"]])
    manifest["ended"] = time.strftime("%FT%TZ", time.gmtime())
    (ev / "lane.json").write_text(json.dumps(manifest, indent=1))
    report.write_text(json.dumps({"tests": rows}, indent=1))
    return 0 if all(r["status"] == "pass" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
