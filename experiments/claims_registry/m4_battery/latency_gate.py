#!/usr/bin/env python3
"""Latency gate before a paid Market 4 run (RUBRIC.md 9 item 5): replay ONE recorded prompt against the pinned
provider order and model, N times, and exit non-zero if the median latency is more than 3x the recorded one.

THIS SCRIPT CALLS A PAID API (OpenRouter). It is run by hand, on the owner's go, before a paid run. It is not part
of any check and nothing imports it. At the recorded size (2,968 prompt tokens, 97 completion tokens) five calls
cost a fraction of a cent; --dry-run sends nothing and prints what would be sent.

The recorded prompt (the default; chosen because it is published in full with its latency, is small, and is a call
every probe makes):

  run        47566449980 ("Smoke test, 10 cases", 2026-12-05; engine ed1d7ac92, the agent 3.0 candidate; model
             qwen/qwen3.6-35b-a3b, provider order DeepInfra,Parasail, seed 20261022), published at full_traces in
             docs/explorer/data/runs/47566449980/
  task       e62c8e63-4e8c-43e5-9e56-61a33f4bb6f5 (episode xa-12)
  call       the IRIS-F fidelity call (response model FidelityResult), prompt_hash
             501b4fa5750d70f3dbaa0162cd7b5bb2de9c4a99cd2fbd7e15b860fb2d6ec241
  recorded   duration_ms 3095.84 (the engine's own measure of that call), served by DeepInfra, status ok, first
             attempt, max_tokens 4096, temperature 0.0, JSON mode

The prompt is read from that file at run time and its sha256 is checked against the recorded prompt_hash; the
recorded latency, model, seed, temperature and max_tokens are read from the same record, not typed here.

What the gate does and does not say. One recorded call is one sample: the reference is 3.1 s on one day. The gate
answers "is the provider several times slower than when that run was made", which is the condition under which run
47003637963 hit 62 interact timeouts. It does not predict an episode's duration and it is not a result. The engine
sends this call through instructor; this script sends the same messages and settings with the standard library,
so its latency is the provider's for the same request body, measured from this machine.

The OpenRouter key is read from ~/.openrouter_key at run time and is never printed, logged or written.

  python3 latency_gate.py [--n 5] [--factor 3.0] [--provider-order DeepInfra,Parasail] [--model <id>] [--dry-run]

Exit 0: median <= factor x recorded. Exit 1: median above it (the run waits). Exit 2: the gate could not measure
(no key, record not found, hash mismatch, a call failed, or fewer than --min-ok calls served by a pinned provider).
"""
import argparse
import gzip
import hashlib
import json
import os
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_TASK_FILE = ROOT / "docs/explorer/data/runs/47566449980/e62c8e63-4e8c-43e5-9e56-61a33f4bb6f5.json.gz"
DEFAULT_PROMPT_HASH = "501b4fa5750d70f3dbaa0162cd7b5bb2de9c4a99cd2fbd7e15b860fb2d6ec241"
DEFAULT_PROVIDER_ORDER = "DeepInfra,Parasail"  # the workflow's default (market4_correction_eval.yml provider_order)
URL = "https://openrouter.ai/api/v1/chat/completions"


def recorded_call(task_file, prompt_hash):
    """The LLM_CALL record with this prompt_hash in a published explorer task file, its prompt verified."""
    doc = json.load(gzip.open(task_file, "rt", encoding="utf-8"))
    for tr in doc.get("traces") or []:
        for c in tr.get("components") or []:
            d = c.get("data") or {}
            if c.get("event_type") == "LLM_CALL" and d.get("prompt_hash") == prompt_hash:
                if hashlib.sha256(d["prompt"].encode("utf-8")).hexdigest() != prompt_hash:
                    sys.exit(f"exit 2: {task_file}: the prompt text does not hash to its recorded prompt_hash")
                if d.get("status") != "ok" or not d.get("duration_ms"):
                    sys.exit("exit 2: the recorded call is not an ok call with a duration")
                return {"run": doc.get("run"), "task_id": doc.get("task_id"), "episode": doc.get("episode"), **d}
    sys.exit(f"exit 2: no LLM_CALL with prompt_hash {prompt_hash} in {task_file}")


def body_for(rec, model, provider_order):
    body = {"model": model, "messages": json.loads(rec["prompt"]), "temperature": rec.get("sent_temperature", 0.0),
            "max_tokens": rec.get("sent_max_tokens") or 4096, "response_format": {"type": "json_object"},
            # as the engine sends on OpenRouter: reasoning off, the provider preference, no data retention
            "reasoning": {"enabled": False}, "usage": {"include": True},
            "provider": {"order": provider_order, "data_collection": "deny"}}
    if rec.get("sent_seed") is not None:
        body["seed"] = rec["sent_seed"]
    return body


def read_key():
    path = os.path.expanduser("~/.openrouter_key")
    try:
        key = open(path, encoding="utf-8").read().strip()
    except OSError:
        sys.exit("exit 2: no key file at ~/.openrouter_key")
    if not key:
        sys.exit("exit 2: ~/.openrouter_key is empty")
    return key


def one_call(key, body, timeout):
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.load(resp)
    except urllib.error.HTTPError as e:
        # the response body of an error names the cause (402, 429, provider error); it never holds the key
        return {"ok": False, "latency_s": round(time.monotonic() - t0, 2), "error": f"HTTP {e.code}",
                "detail": e.read(400).decode("utf-8", "replace")}
    except Exception as e:  # timeout, connection
        return {"ok": False, "latency_s": round(time.monotonic() - t0, 2), "error": type(e).__name__}
    dt = round(time.monotonic() - t0, 2)
    if out.get("error") or not out.get("choices"):
        return {"ok": False, "latency_s": dt, "error": "provider error", "detail": json.dumps(out.get("error"))[:400]}
    usage = out.get("usage") or {}
    return {"ok": True, "latency_s": dt, "served_by": out.get("provider"), "served_model": out.get("model"),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cost_usd": usage.get("cost")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task-file", default=str(DEFAULT_TASK_FILE), help="a published explorer task file (.json.gz)")
    ap.add_argument("--prompt-hash", default=DEFAULT_PROMPT_HASH, help="prompt_hash of the recorded LLM_CALL to replay")
    ap.add_argument("--n", type=int, default=5, help="how many times to send it (default 5)")
    ap.add_argument("--factor", type=float, default=3.0, help="fail when median > factor x recorded (default 3.0)")
    ap.add_argument("--provider-order", default=DEFAULT_PROVIDER_ORDER, help="the pinned OPENROUTER_PROVIDER_ORDER")
    ap.add_argument("--model", default="", help="model id (default: the recorded call's)")
    ap.add_argument("--timeout", type=float, default=420.0, help="per-call timeout in seconds")
    ap.add_argument("--min-ok", type=int, default=0, help="calls that must succeed on a pinned provider (default: all)")
    ap.add_argument("--out", default="", help="write the measurement as JSON here (for the run notes)")
    ap.add_argument("--dry-run", action="store_true", help="send nothing; print the record and the request settings")
    a = ap.parse_args()

    rec = recorded_call(a.task_file, a.prompt_hash)
    model = a.model or rec["model"]
    order = [p.strip() for p in a.provider_order.split(",") if p.strip()]
    ref_s = float(rec["duration_ms"]) / 1000.0
    body = body_for(rec, model, order)
    print(f"recorded call: run {rec['run']}, episode {rec['episode']}, task {rec['task_id']}, "
          f"{rec.get('response_model')} ({rec.get('handler_name')}), prompt_hash {a.prompt_hash[:16]}")
    print(f"recorded: {ref_s:.2f} s, served by {rec.get('served_by')}, model {rec.get('served_model')}, "
          f"{rec.get('prompt_tokens')} prompt tokens, {rec.get('completion_tokens')} completion tokens")
    print(f"replay: model {model}, provider order {order}, n={a.n}, seed {body.get('seed')}, "
          f"temperature {body['temperature']}, max_tokens {body['max_tokens']}; fail above {a.factor:g} x "
          f"{ref_s:.2f} s = {a.factor * ref_s:.2f} s")
    if model != rec["model"]:
        print(f"NOTE: the model differs from the recorded one ({rec['model']}); the reference latency is that model's")
    if a.dry_run:
        print("dry run: nothing sent")
        return 0
    if a.n < 3:
        sys.exit("exit 2: --n under 3 gives no median worth reading")

    key = read_key()
    calls = []
    for i in range(a.n):
        r = one_call(key, body, a.timeout)
        calls.append(r)
        print(f"  call {i + 1}: " + (f"{r['latency_s']:.2f} s, served by {r.get('served_by')}" if r["ok"]
                                     else f"FAILED after {r['latency_s']:.2f} s: {r['error']} {r.get('detail', '')}"))
    del key
    ok = [r for r in calls if r["ok"]]
    pinned = [r for r in ok if not order or str(r.get("served_by")) in order]
    need = a.min_ok or a.n
    result = {"recorded": {k: rec.get(k) for k in ("run", "episode", "task_id", "prompt_hash", "duration_ms",
                                                    "served_by", "model", "prompt_tokens", "completion_tokens")},
              "model": model, "provider_order": order, "n": a.n, "factor": a.factor, "calls": calls,
              "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    code = 0
    if len(pinned) < need:
        print(f"exit 2: {len(pinned)} of {a.n} calls succeeded on a pinned provider ({len(ok)} succeeded at all); "
              f"{need} needed. The gate did not measure; the run waits.")
        code = 2
    else:
        med = statistics.median(r["latency_s"] for r in pinned)
        result.update(median_s=med, ratio=round(med / ref_s, 2))
        print(f"median {med:.2f} s over {len(pinned)} calls = {med / ref_s:.2f} x the recorded {ref_s:.2f} s "
              f"(min {min(r['latency_s'] for r in pinned):.2f}, max {max(r['latency_s'] for r in pinned):.2f})")
        if med > a.factor * ref_s:
            print(f"exit 1: the median is more than {a.factor:g} x the recorded latency. The paid run waits.")
            code = 1
        else:
            print("exit 0: within the limit. Measured from this machine at this time, on one prompt.")
    result["exit"] = code
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
