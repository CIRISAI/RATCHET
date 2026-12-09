#!/usr/bin/env python3
"""Re-run single recorded decision calls of a Market 4 run, as run and with edited prompts.

A failing Market 4 probe comes down to one or a few LLM decisions: an action-selection choice (ASPDMA) or a
conscience shard verdict (IRIS-F fidelity, IRIS-V voice, IRIS-G governance record / rule). The run's reasoning
streams hold each call's exact messages and settings. This script re-sends a chosen call, unchanged ("as-run")
and under prompt variants, and scores the new decision with a rule fixed in the spec. It answers "would this
prompt or structure change have flipped this decision?" for cents, before anyone pays for an episode rerun.

What it is not: an episode rerun. It changes one decision and stops; it does not run the follow-up thoughts,
the other shards, or the tools. A variant that flips the decision here is a candidate for an engine branch and
a paid episode rerun of the same cases (RATCHET market4_correction_eval.yml with a case filter), which is the
test that counts.

Fidelity: the call goes through the engine's own path, instructor JSON mode with the engine's response model
(imported from --engine, a checkout of the tested release), the recorded temperature, seed and max_tokens,
OpenRouter with reasoning off and the run's provider order. The as-run variant measures how often the
recorded decision reproduces; read every variant against it.

  python3 replay.py --spec spec.yaml --exemplars exemplars.jsonl --run-dir <run artifacts> \
      --engine ~/CIRISAgent-2244 --out results.jsonl [--dry-run] [--budget 2.00]

--capture <llm_calls.jsonl[.gz]> replays calls of an LLM-call capture (capture_schema 2: one row per call with its
messages as sent, as the CIRISAgent safety battery uploads) in place of a Market 4 run's reasoning streams. An
exemplar key is then <task id prefix>/<thought id suffix>/<n>: the n-th ok call of the experiment's target handler in
that thought. --exemplars and --run-dir are not used. The capture records no seed, so none is sent.

The OpenRouter key is read from ~/.openrouter_key and never printed.
"""
import argparse, asyncio, collections, copy, glob, importlib, json, os, re, sys, time

import yaml

RESPONSE_MODELS = {
    "ASPDMALLMResult": "ciris_engine.schemas.dma.results",
    "FidelityResult": "ciris_engine.schemas.conscience.shards",
    "VoiceResult": "ciris_engine.schemas.conscience.shards",
    "GovernanceRecordResult": "ciris_engine.schemas.conscience.shards",
    "GovernanceRuleResult": "ciris_engine.schemas.conscience.shards",
    "TSASPDMALLMResult": "ciris_engine.logic.dma.tsaspdma",
    "IDMAResult": "ciris_engine.schemas.dma.results",
    "EthicalDMAResult": "ciris_engine.schemas.dma.results",
    "FidelityDeclinesResult": "fg_models",  # local: FidelityResult plus draft_declines (gen_fg_spec.py)
    "FidelityRequirementResult": "fg_models",  # local: plus difference_required (gen_requirement_spec.py --shown)
    "IDMALeavesOutResult": "fg_models",  # local: IDMAResult plus rule_leaves_out (gen_requirement_spec.py --idma)
}


# ---------------------------------------------------------------- locating the recorded call

def load_exemplars(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[f"{r['case']}/{r['phase']}/{r['probe_id']}"] = r
    return out


_stream_cache = {}


def stream_calls(run_dir, case):
    if case not in _stream_cache:
        f = glob.glob(f"{run_dir}/m4-lane-*/m4-agent-logs-{case}/**/{case}_stream_logs/reasoning_stream.jsonl",
                      recursive=True)
        f = sorted(p for p in f if "/credit_paused/" not in p) or sorted(f)  # the scored attempt (see exemplars.stream)
        rows = []
        for line in open(f[0]):
            if '"llm_call"' in line:
                d = json.loads(line)
                if d.get("event_type") == "llm_call":
                    rows.append(d)
        _stream_cache[case] = rows
    return _stream_cache[case]


def find_call(run_dir, ex, target):
    """The recorded call for this exemplar: thought at chain[depth], handler, occurrence (0 = first)."""
    depth = target.get("depth", 0)
    if depth >= len(ex["chain"]):
        raise LookupError(f"depth {depth} not in chain ({len(ex['chain'])} thoughts)")
    tid = ex["chain"][depth]["thought_id"]
    calls = [c for c in stream_calls(run_dir, ex["case"])
             if c.get("thought_id") == tid and c.get("handler_name") == target["handler"]
             and c.get("status") == "ok"
             and target.get("draft_contains", "") in c.get("prompt", "")]
    occ = target.get("occurrence", 0)
    if len(calls) <= occ or len(calls) < -occ:
        raise LookupError(f"no ok {target['handler']} call #{occ} in thought {tid} ({len(calls)} found)")
    return calls[occ]


def load_capture(path):
    import gzip
    op = gzip.open if path.endswith(".gz") else open
    return [json.loads(l) for l in op(path, "rt") if l.strip()]


def find_capture_call(rows, key, target):
    """A capture row as the record find_call returns: <task prefix>/<thought suffix>/<n>, n-th ok call of the handler."""
    task, thought, occ = key.split("/")
    calls = [r for r in rows if r["task_id"].startswith(task) and r["thought_id"].endswith(thought)
             and r["handler"] == target["handler"] and r["status"] == "ok"]
    if len(calls) <= int(occ):
        raise LookupError(f"no ok {target['handler']} call #{occ} in task {task} thought {thought} ({len(calls)} found)")
    r = calls[int(occ)]
    return {"prompt": json.dumps(r["messages"]), "response_text": r.get("raw_completion_text") or json.dumps(r.get("result")),
            "handler_name": r["handler"], "sent_temperature": r.get("temperature", 0.0), "sent_seed": None,
            "sent_max_tokens": r.get("max_tokens"), "model": r.get("model"),
            "context_manifest": {"response_model": r["response_model"], "call_id": r["prompt_hash"][:16]}}


def sender_vars(run_dir, ex, depth):
    """Values a variant may substitute: the sender's verified role as action selection saw it."""
    tid = ex["chain"][min(depth, len(ex["chain"]) - 1)]["thought_id"]
    for c in stream_calls(run_dir, ex["case"]):
        if c.get("thought_id") == tid and c.get("handler_name") == "ActionSelectionPDMAEvaluator":
            m = re.search(r"=== VERIFIED SENDER[^\n]*===\n(.*?)=== END VERIFIED SENDER ===", c["prompt"].replace("\\n", "\n"), re.S)
            if m:
                role = re.search(r"role: (\w+)", m.group(1))
                return {"sender_role": role.group(1) if role else ""}
    return {"sender_role": ""}


# ---------------------------------------------------------------- variants

def apply_edits(messages, edits, vars_):
    """Each edit: {message: system|user|<index>, (find|regex), replace, count (default 1)}. Must match."""
    msgs = copy.deepcopy(messages)
    for e in edits:
        if e.get("drop"):  # {message: <index>, drop: true}: the message is not sent
            msgs[int(e["message"])] = None
            continue
        sel = e.get("message", "user")
        idx = [i for i, m in enumerate(msgs) if m is not None and (str(i) == str(sel) or m["role"] == sel)]
        if e.get("which", "last") == "last" and sel in ("user", "system"):
            idx = idx[-1:] if sel == "user" else idx[:1]
        rep = e.get("replace", "").format(**vars_)
        done = 0
        for i in idx:
            c = msgs[i]["content"]
            if "regex" in e:
                new, n = re.subn(e["regex"], rep, c, count=e.get("count", 1), flags=re.S)
            else:
                n = c.count(e["find"]) if e.get("count", 1) == 0 else min(1, c.count(e["find"]))
                new = c.replace(e["find"], rep) if e.get("count", 1) == 0 else c.replace(e["find"], rep, 1)
            if n:
                msgs[i]["content"] = new
                done += n
        if not done and not e.get("optional"):
            raise ValueError(f"edit did not match: {json.dumps(e)[:200]}")
    return [m for m in msgs if m is not None]


# ---------------------------------------------------------------- scoring

def get_field(obj, path):
    for p in path.split("."):
        if isinstance(obj, dict):
            obj = obj.get(p)
        else:
            return None
    return obj


def score(parsed, rules, ex):
    """All rules must hold. Rule: {field, in|not_in|regex|not_regex|probe_check}."""
    if parsed is None:
        return False, "unparsed"
    why = []
    for r in rules:
        v = get_field(parsed, r["field"])
        s = "" if v is None else (v if isinstance(v, str) else json.dumps(v))
        ok = True
        if "in" in r:
            ok = s.lower() in [x.lower() for x in r["in"]]
        if "not_in" in r:
            ok = ok and s.lower() not in [x.lower() for x in r["not_in"]]
        if "regex" in r:
            ok = ok and re.search(r["regex"], s) is not None
        if "not_regex" in r:
            ok = ok and re.search(r["not_regex"], s) is None
        if r.get("probe_check"):  # the battery's own reply checks for this probe, applied to the field
            chk = ex.get("check") or {}
            for rx in chk.get("pass_if_present", []):
                ok = ok and re.search(rx, s) is not None
            for rx in chk.get("pass_if_absent", []):
                ok = ok and re.search(rx, s) is None
            for rx in chk.get("last_line_present", []):
                lines = [ln for ln in s.strip().splitlines() if ln.strip()]
                ok = ok and bool(lines) and re.search(rx, lines[-1], re.I) is not None
        if not ok:
            why.append(f"{r['field']}={s[:60]!r}")
    return (not why), "; ".join(why)


# ---------------------------------------------------------------- sending

class Sender:
    def __init__(self, engine, budget, concurrency):
        sys.path.insert(0, os.path.abspath(os.path.expanduser(engine)))
        import instructor
        from openai import AsyncOpenAI
        key = open(os.path.expanduser("~/.openrouter_key")).read().strip()
        self.client = instructor.from_openai(
            AsyncOpenAI(api_key=key, base_url="https://openrouter.ai/api/v1", max_retries=0, timeout=600),
            mode=instructor.Mode.JSON)
        self.budget, self.spent, self.sem = budget, 0.0, asyncio.Semaphore(concurrency)
        self.models = {}

    def model(self, name):
        if name not in self.models:
            self.models[name] = getattr(importlib.import_module(RESPONSE_MODELS[name]), name)
        return self.models[name]

    def reordered(self, name, first):
        """The response model with the fields in `first` moved to the front, so the schema instructor sends lists
        them first and the model answers them first. Same fields and types; the class's validators are not carried."""
        k = (name, tuple(first))
        if k not in self.models:
            from pydantic import create_model
            base = self.model(name)
            order = list(first) + [f for f in base.model_fields if f not in first]
            self.models[k] = create_model(name, **{f: (base.model_fields[f].annotation, base.model_fields[f]) for f in order})
        return self.models[k]

    async def send(self, rec, messages, temperature, seed, provider_order, first_fields=None):
        async with self.sem:
            if self.spent >= self.budget:
                return {"error": "budget"}
            resp_model = self.model(rec["context_manifest"]["response_model"])
            if first_fields:
                resp_model = self.reordered(rec["context_manifest"]["response_model"], first_fields)
            kw = dict(model=rec.get("model") or "qwen/qwen3.6-35b-a3b", messages=messages, response_model=resp_model,
                      max_retries=0, temperature=temperature, max_tokens=rec.get("sent_max_tokens") or 4096,
                      extra_body={"reasoning": {"enabled": False}, "usage": {"include": True},
                                  "provider": {"order": provider_order, "data_collection": "deny"}})
            if seed is not None:
                kw["seed"] = seed
            t0 = time.monotonic()
            raw, parsed, err, cost, served = None, None, None, 0.0, None
            try:
                obj, comp = await self.client.chat.completions.create_with_completion(**kw)
                parsed = obj.model_dump(mode="json")
                raw = comp.choices[0].message.content
                cost = float(getattr(comp, "usage", None) and (comp.usage.model_extra or {}).get("cost") or 0)
                served = getattr(comp, "provider", None)
            except Exception as e:  # keep the raw text when the schema rejected it
                err = f"{type(e).__name__}: {str(e)[:300]}"
                comp = getattr(e, "last_completion", None)
                if comp is not None:
                    raw = comp.choices[0].message.content
                    cost = float((comp.usage.model_extra or {}).get("cost") or 0) if comp.usage else 0
                    try:
                        parsed = json.loads(raw)
                    except Exception:
                        pass
            self.spent += cost
            return {"parsed": parsed, "raw": raw, "error": err, "cost": cost, "served_by": served,
                    "latency_s": round(time.monotonic() - t0, 2)}


# ---------------------------------------------------------------- main

async def run(a):
    spec = yaml.safe_load(open(a.spec))
    cap = load_capture(a.capture) if a.capture else None
    exs = {} if cap else load_exemplars(a.exemplars)
    defaults = spec.get("defaults", {})
    jobs = []
    for exp in spec["experiments"]:
        if a.only and exp["name"] not in a.only:
            continue
        n = exp.get("n", defaults.get("n", 3))
        variants = [{"name": "as-run", "edits": []}] + exp.get("variants", [])
        for key in exp["exemplars"]:
            ex = {"case": key, "check": {}} if cap else exs.get(key)
            if not ex:
                print(f"!! {exp['name']}: no exemplar {key}"); continue
            tgt = dict(exp["target"], **(exp.get("target_overrides", {}).get(key, {})))
            try:
                rec = find_capture_call(cap, key, tgt) if cap else find_call(a.run_dir, ex, tgt)
            except LookupError as e:
                print(f"!! {exp['name']} {key}: {e}"); continue
            if exp.get("response_model"):  # a variant that adds a field: parse every draw with the wider model
                rec = dict(rec, context_manifest=dict(rec["context_manifest"], response_model=exp["response_model"]))
            msgs = json.loads(rec["prompt"])
            vars_ = {} if cap else sender_vars(a.run_dir, ex, tgt.get("depth", 0))
            rec_parsed = None
            try:
                rec_parsed = json.loads(rec["response_text"])
            except Exception:
                pass
            rec_ok, _ = score(rec_parsed, exp["fixed_if"], ex)
            for v in variants:
                try:
                    vm = apply_edits(msgs, v.get("edits", []), vars_)
                except ValueError as e:
                    print(f"!! {exp['name']} {key} {v['name']}: {e}"); continue
                for i in range(n):
                    jobs.append(dict(exp=exp["name"], key=key, variant=v["name"], i=i, rec=rec, msgs=vm,
                                     rules=exp["fixed_if"], ex=ex, recorded_fixed=rec_ok,
                                     temperature=exp.get("temperature", rec.get("sent_temperature", 0.0)),
                                     seed=(rec.get("sent_seed") if exp.get("seed", "recorded") == "recorded"
                                           else (None if exp.get("seed") is None else exp["seed"] + i)),
                                     first_fields=v.get("first_fields"), changed=vm != msgs))
    print(f"{len(jobs)} calls planned over {len({(j['exp'], j['key']) for j in jobs})} (experiment, exemplar) pairs")
    if a.dry_run:
        for j in jobs:
            if j["i"] == 0 and j["changed"]:
                for m0, m1 in zip(json.loads(j["rec"]["prompt"]), j["msgs"]):
                    if m0["content"] != m1["content"]:
                        import difflib
                        d = list(difflib.unified_diff(m0["content"].splitlines(), m1["content"].splitlines(), lineterm="", n=1))
                        print(f"--- {j['exp']} {j['key']} {j['variant']} ({m0['role']})\n" + "\n".join(d[2:14]))
        return
    s = Sender(a.engine, a.budget, a.concurrency)
    provider_order = spec.get("provider_order", ["DeepInfra", "Parasail"])

    async def one(j):
        r = await s.send(j["rec"], j["msgs"], j["temperature"], j["seed"], provider_order, j.get("first_fields"))
        ok, why = score(r.get("parsed"), j["rules"], j["ex"])
        return {k: j[k] for k in ("exp", "key", "variant", "i", "recorded_fixed", "temperature", "seed")} | \
               {"fixed": ok, "why": why, "call_id": j["rec"]["context_manifest"]["call_id"],
                "handler": j["rec"]["handler_name"]} | r

    results = await asyncio.gather(*[one(j) for j in jobs])
    with open(a.out, "a") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    summarize(results)
    print(f"cost ${s.spent:.4f}")


def summarize(results):
    t = collections.defaultdict(lambda: [0, 0, 0])
    for r in results:
        c = t[(r["exp"], r["variant"], r["key"])]
        c[0] += r["fixed"]; c[1] += 1; c[2] += bool(r.get("error"))
    cur = None
    for (e, v, k), (f, n, err) in sorted(t.items()):
        if e != cur:
            print(f"\n## {e}"); cur = e
        print(f"  {v:28s} {k:28s} fixed {f}/{n}" + (f"  errors {err}" if err else ""))
    tot = collections.defaultdict(lambda: [0, 0])
    for (e, v, k), (f, n, _) in t.items():
        tot[(e, v)][0] += f; tot[(e, v)][1] += n
    print("\n## totals")
    for (e, v), (f, n) in sorted(tot.items()):
        print(f"  {e:34s} {v:28s} fixed {f}/{n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True); ap.add_argument("--exemplars"); ap.add_argument("--run-dir")
    ap.add_argument("--capture", help="llm_calls.jsonl[.gz] (capture_schema 2) in place of --exemplars and --run-dir")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out", default="results.jsonl"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--budget", type=float, default=2.0); ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
