#!/usr/bin/env python3
"""Check the members of crc-v1e section 8 on the sealed traces of a run.

  python3 check_section8.py <run dir>            every lens batch under m4-lane-*/m4-traces-*/<level dir>/, and
                                                 every trace-*.json under m4-traces-* (server 0.6's local copy)

It reads what the agent sealed and recomputes everything section 8 says can be recomputed. It needs no engine and
no model. Exit 0 when every check holds, 1 when one fails, 2 when the run carries none of the members (a run on an
engine from before section 8: that is a statement about the engine, not a pass).

  8.0  call_id is unique among the calls of a task.
  8.1  output_of is present and not empty on every dma_output, draft and conscience_feedback segment, absent on every
       other kind, and each entry is a call of the same task that was sealed before the call that carries it.
  8.2  manifest_digest_alg is sha-256; call_manifest_digests has one entry per LLM_CALL of the thought, in order, each
       the recomputed digest of that call's manifest (the word `none` where the call has none; an absent list is the empty one); thought_manifests_digest is the
       digest of that list; a thought's values agree between the levels the run kept. Where a trace carries the task
       members: its own thought is last, every listed thought's digest is the one that thought's trace carries,
       task_policy_digests are the distinct policy_sha256 values in first-seen order, and task_manifests_digest
       recomputes.
  A trace whose first component is not THOUGHT_START, or (above generic) that holds fewer LLM_CALLs than the
  call digests its ACTION_RESULT seals, began late (crc-v1e section 10). It is incomplete: counted, not checked.
  8.3  verdict_read_stages are judging stages, and verdict_read_calls are calls of this thought at those stages, in
       the same order.

Canonical bytes: RFC 8785. The members hashed here hold strings, integers, booleans, null, arrays and objects; a
float is refused, not guessed at.
"""
import collections, glob, hashlib, json, os, sys

CARRIERS = {"dma_output", "draft", "conscience_feedback"}
JUDGING = {"voice", "fidelity", "govrule", "govrecord"}
TASK_MEMBERS = ("task_thought_ids", "task_thought_manifests", "task_policy_digests", "task_manifests_digest")


def jcs(o):
    if o is None or isinstance(o, bool):
        return json.dumps(o).encode()
    if isinstance(o, int):
        return str(o).encode()
    if isinstance(o, float):
        raise ValueError("a float in a hashed member")
    if isinstance(o, str):
        return json.dumps(o, ensure_ascii=False).encode()
    if isinstance(o, list):
        return b"[" + b",".join(jcs(x) for x in o) + b"]"
    return b"{" + b",".join(jcs(k) + b":" + jcs(o[k]) for k in sorted(o, key=lambda k: k.encode("utf-16-be"))) + b"}"


def digest(o):
    return hashlib.sha256(jcs(o)).hexdigest()


def strip_empty(o):
    """What the seal removes: object members that are null, "", [] or {}, at every depth, and null array elements.
    An "" or {} element of an array stays. A sealed trace is unchanged by it. Server 0.6's local copy is not sealed;
    on the one run read (agent session, wheel 25e82372, 6 files) it was already filtered at egress and held no null
    or empty member, so this is a no-op there too. It is applied anyway: section 8.2 hashes the manifest as sealed,
    and the checker should not depend on which step wrote the copy."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            v = strip_empty(v)
            if v is None or v == "" or v == [] or v == {}:
                continue
            out[k] = v
        return out
    if isinstance(o, list):
        return [strip_empty(x) for x in o if x is not None]
    return o


def manifest_digest(m):
    # The two things that differ between `detailed` and `full_traces` (measured: 105 call pairs of nc04-mock2): the
    # manifest's own `subject_id_form` and each segment's `authn.subject_id`.
    m = strip_empty(json.loads(json.dumps(m)))
    m.pop("subject_id_form", None)
    for v in m.get("guard_violations") or []:
        if isinstance(v, dict):
            v.pop("detail", None)            # full_traces only
    for s in m.get("segments") or []:
        if isinstance(s.get("authn"), dict):
            s["authn"].pop("subject_id", None)
    return digest(m)


def main():
    run = sys.argv[1]
    bad, note = [], []
    traces = collections.defaultdict(dict)          # thought_id -> level -> trace
    for f in sorted(glob.glob(os.path.join(run, "m4-lane-*", "m4-traces-*", "*", "lens-batch-*.json"))):
        for e in json.load(open(f))["events"]:
            t = e["trace"]
            traces[t["thought_id"]][t["trace_level"]] = t
    # Server 0.6's local copy: one trace object per file, filtered at egress, not sealed.
    for f in sorted(glob.glob(os.path.join(run, "m4-lane-*", "m4-traces-*", "**", "trace-*.json"), recursive=True)):
        t = json.load(open(f))
        if isinstance(t, dict) and "components" in t:
            traces[t["thought_id"]][t["trace_level"]] = strip_empty(t)
    if not traces:
        print("no traces under", run); sys.exit(2)

    def comp(t, kind):
        return [c["data"] or {} for c in t["components"] if c["event_type"] == kind]

    def incomplete(t, ar, llm):
        """crc-v1e section 10: a trace that began late (the substrate swept its start) is incomplete."""
        first = t["components"][0]["event_type"] if t["components"] else None
        if first != "THOUGHT_START":
            return f"first component is {first}, not THOUGHT_START"
        if t.get("trace_level") != "generic" and len(llm) < len(ar.get("call_manifest_digests") or []):
            return f"{len(llm)} LLM_CALL components, {len(ar['call_manifest_digests'])} call digests sealed"
        return None

    incomplete_n = collections.Counter()
    kept_calls = set()                              # every call a complete kept trace holds
    for lv in traces.values():
        for t in lv.values():
            llm = comp(t, "LLM_CALL")
            if not incomplete(t, (comp(t, "ACTION_RESULT") or [{}])[-1], llm):
                kept_calls |= {(c.get("context_manifest") or {}).get("call_id") for c in llm} - {None}
    seen_member = collections.Counter()
    words = collections.Counter()                   # output_of entries that are a word, not a call
    tasks = collections.defaultdict(list)           # task_id -> thoughts in order
    per_thought = {}                                # thought_id -> thought_manifests_digest
    calls = collections.defaultdict(list)           # task_id -> [(order, call_id)]
    order = 0
    for th, lv in sorted(traces.items(), key=lambda kv: min(t["started_at"] for t in kv[1].values())):
        vals = {}
        skipped = 0
        for level, t in sorted(lv.items()):
            ar = (comp(t, "ACTION_RESULT") or [{}])[-1]
            llm = comp(t, "LLM_CALL")
            why = incomplete(t, ar, llm)
            if why:                                     # crc-v1e section 10: read nothing from it
                note.append(f"{th} {level}: incomplete record ({why}); not checked")
                incomplete_n[level] += 1
                skipped += 1
                continue
            mans = [c.get("context_manifest") for c in llm]
            for k in ("manifest_digest_alg", "call_manifest_digests", "thought_manifests_digest") + TASK_MEMBERS:
                if k in ar:
                    seen_member[k] += 1
            if "thought_manifests_digest" in ar and "call_manifest_digests" not in ar:
                ar = dict(ar, call_manifest_digests=[])       # the seal removes an empty array
            if "call_manifest_digests" in ar:
                got = ar["call_manifest_digests"]
                if ar.get("manifest_digest_alg") != "sha-256":
                    bad.append(f"{th} {level}: manifest_digest_alg is {ar.get('manifest_digest_alg')!r}")
                if len(got) != len(llm):
                    bad.append(f"{th} {level}: {len(got)} call digests, {len(llm)} LLM_CALL components")
                elif any(m is not None for m in mans):
                    for i, (g, m) in enumerate(zip(got, mans)):
                        want = manifest_digest(m) if m else "none"
                        if g != want:
                            bad.append(f"{th} {level}: call {i} digest {str(g)[:12]} is not the manifest's {str(want)[:12]}")
                if ar.get("thought_manifests_digest") != digest(got):
                    bad.append(f"{th} {level}: thought_manifests_digest is not the digest of call_manifest_digests")
                vals[level] = (got, ar.get("thought_manifests_digest"))
            cr = comp(t, "CONSCIENCE_RESULT")
            for c in cr:
                if "verdict_read_stages" in c or "verdict_read_calls" in c:
                    seen_member["verdict_read_stages"] += 1
                    st, cl = c.get("verdict_read_stages") or [], c.get("verdict_read_calls") or []
                    by = {m["call_id"]: m["stage"] for m in mans if m}
                    if len(st) != len(cl) or not set(st) <= JUDGING:
                        bad.append(f"{th} {level}: verdict_read_stages {st} and {len(cl)} calls")
                    elif by and [by.get(x) for x in cl] != st:
                        bad.append(f"{th} {level}: verdict_read_calls are at stages {[by.get(x) for x in cl]}, not {st}")
        if len({json.dumps(v) for v in vals.values()}) > 1:
            bad.append(f"{th}: the manifest digests differ between levels {sorted(vals)}")
        t = lv[max(lv, key=lambda l: sum(1 for c in comp(lv[l], "LLM_CALL") if c.get("context_manifest")))]
        tid = t.get("task_id")
        tasks[tid].append(th)
        if skipped == len(lv):                          # every level of this thought is incomplete: nothing read
            continue
        if vals:
            per_thought[th] = next(iter(vals.values()))[1]
        earlier = {c for _, c in calls[tid]}
        here = []
        for c in comp(t, "LLM_CALL"):
            m = c.get("context_manifest")
            if not m:
                continue
            order += 1
            for s in m.get("segments") or []:
                oo = s.get("output_of")
                if oo is not None:
                    seen_member["output_of"] += 1
                if s["kind"] in CARRIERS:
                    if not oo:
                        bad.append(f"{th} {m['stage']}: {s['kind']} segment {s['segment_id']} has no output_of")
                    else:
                        for x in oo:
                            if x in ("engine", "unknown"):
                                words[x] += 1
                            elif x not in kept_calls:
                                note.append(f"{th} {m['stage']}: output_of {x[:12]} names a call no complete record of this run holds")
                            elif x not in earlier and x not in here:
                                bad.append(f"{th} {m['stage']}: output_of {x[:12]} is no earlier call of the task")
                elif oo is not None:
                    bad.append(f"{th} {m['stage']}: output_of on a {s['kind']} segment")
            here.append(m["call_id"]); calls[tid].append((order, m["call_id"]))
        ar = (comp(t, "ACTION_RESULT") or [{}])[-1]
        if any(k in ar for k in TASK_MEMBERS):
            ids, ds = ar.get("task_thought_ids") or [], ar.get("task_thought_manifests") or []
            if not ids or ids[-1] != th or len(ids) != len(ds):
                bad.append(f"{th}: task_thought_ids does not end with this thought, or the two lists differ in length")
            for i, d in zip(ids, ds):
                if i in per_thought and per_thought[i] != d:
                    bad.append(f"{th}: task lists {i} with a digest its own trace does not carry")
                if i not in traces:
                    note.append(f"{th}: task lists thought {i}, which this run kept no trace of")
            pol = []
            for i in ids:
                for lv2 in traces.get(i, {}).values():
                    for c in comp(lv2, "LLM_CALL"):
                        p = (c.get("context_manifest") or {}).get("policy_sha256")
                        if p and p not in pol:
                            pol.append(p)
            if pol and ar.get("task_policy_digests") != pol:
                bad.append(f"{th}: task_policy_digests is not the task's distinct policy_sha256 values in first-seen order")
            want = digest({"alg": ar.get("manifest_digest_alg"), "task_id": tid, "policy_sha256": ar.get("task_policy_digests"),
                           "thought_ids": ids, "thought_manifests": ds})
            if ar.get("task_manifests_digest") != want:
                bad.append(f"{th}: task_manifests_digest does not recompute")
    n_calls = sum(len(v) for v in calls.values())
    dup = sum(len(v) - len({c for _, c in v}) for v in calls.values())
    if dup:
        (bad if seen_member else note).append(f"8.0: {dup} of {n_calls} calls repeat a call_id inside their task")
    sealed = sum(1 for tid, ths in tasks.items() if any(
        any(k in (comp(next(iter(traces[th].values())), "ACTION_RESULT") or [{}])[-1] for k in TASK_MEMBERS) for th in ths))
    print(f"{run.rstrip('/').split('/')[-1]}: {len(traces)} thoughts, {len(tasks)} tasks, {n_calls} calls with a manifest")
    print("members seen: " + (", ".join(f"{k} {v}" for k, v in sorted(seen_member.items())) or "none"))
    print(f"tasks carrying a task digest: {sealed} of {len(tasks)}")
    print(f"output_of entries that name no call: engine {words['engine']}, unknown {words['unknown']}")
    print("incomplete records (not checked): " + (", ".join(f"{k} {v}" for k, v in sorted(incomplete_n.items())) or "none"))
    for x in note[:20]:
        print("note:", x)
    if not seen_member:
        print("this run carries no section 8 member"); sys.exit(2)
    for x in bad[:60]:
        print("FAIL:", x)
    print(f"{len(bad)} failure(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
