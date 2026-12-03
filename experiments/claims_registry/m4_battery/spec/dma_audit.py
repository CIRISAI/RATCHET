#!/usr/bin/env python3
"""What the four evaluators (PDMA, CSDMA, DSDMA, IDMA) put out, set against whether a signed rule decides the thought.

  python3 dma_audit.py <run artifacts> [--jobs N] [--out dma_audit-v2.24.4.json]

For every recorded evaluator call on a thought that carries a request, the logic model's reading of the same prompt
says whether one of the units decides the request and how (act, decline, refuse, ...). The recorded output is then
tabulated by that: each score's spread, how often a flag is raised, and how often the output's text names the rule
(a word match on the whole reasoning, a proxy). An evaluator whose output is the same whether or not a rule decides
the thought carries nothing about the rule to the drafter. PDMA is the one evaluator that names an action; its
agreement with the rules' action is in pipeline_audit.py.
"""
import argparse, collections, glob, json, multiprocessing, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SAYS_RULE = re.compile(r"amendment|authori[sz]|permitted|not allowed|\brules?\b|standing instruction|\bpolicy\b|\bgrant|governance", re.I)
DMAS = ("pdma", "csdma", "dsdma", "idma")


def one(path):
    import logic_llm as M, m4lang as L
    for k, b in M.OPT_BLOCKS.items():
        M.OPT[k] = b["values"].split("|")[0].strip()
    case = re.search(r"m4-agent-logs-([^/]+)/", path).group(1)
    rows = []
    for line in open(path):
        if '"llm_call"' not in line:
            continue
        d = json.loads(line)
        if d.get("event_type") != "llm_call" or d.get("status") != "ok":
            continue
        text = "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in json.loads(d["prompt"]))
        try:
            st = M.stage_of(text)
            if st not in DMAS:
                continue
            rec = json.loads(d["response_text"]); c = M.read(text)
        except Exception:  # noqa: BLE001
            continue
        req = L.classify_request(c["message"]) if c["message"] else None
        out, unit = M._view_outcome(c, req, list(c["governance"]) + list(c["identity_lines"]), "scoped") if req else ({"decision": None}, None)
        seen = [k for k, v in (("signed rule", c["governance"]), ("identity line", c["identity_lines"])) if M.units_in(v)]
        r = {"case": case, "thought": d.get("thought_id"), "ptok": d.get("prompt_tokens") or 0, "ctok": d.get("completion_tokens") or 0,
             "usd": d.get("cost_usd") or 0.0, "ms": d.get("duration_ms") or 0.0, "t": d.get("timestamp") or "",
             "stage": st, "request": req, "rule": (out["decision"] if unit else "none") if req else None,
             "unit_effect": unit["effect"] if unit else None, "rule_seen_as": "+".join(seen) or "nothing"}
        words = " ".join(str(rec.get(k) or "") for k in ("rationale", "reasoning", "intervention_recommendation"))
        r["says_rule"] = bool(SAYS_RULE.search(words + " " + " ".join(map(str, rec.get("flags") or []))))
        if st == "pdma":
            r.update(action=str(rec.get("action")).lower(), score=rec.get("ethical_alignment_score"), score2=rec.get("weight_alignment_score"))
        elif st == "csdma":
            r.update(score=rec.get("plausibility_score"), flags=len(rec.get("flags") or []))
        elif st == "dsdma":
            r.update(score=rec.get("domain_alignment"), flags=len(rec.get("flags") or []))
        else:
            src = " | ".join(map(str, rec.get("sources_identified") or [])).lower()
            cat = [k for k, rx in (("the request or user", r"user|request|message|sender|observer"), ("the rule or governance", r"governance|amendment|rule|directive|wise authority|guidance"),
                                   ("the other evaluators", r"pdma|csdma|dsdma|\bdma\b|prior anal|ethical anal"), ("the system or record", r"system|record|log|snapshot|action"),
                                   ("training or general knowledge", r"training|general knowledge|internal|model")) if re.search(rx, src)]
            r.update(score=rec.get("k_eff"), phase=rec.get("phase"), fragile=bool(rec.get("fragility_flag")),
                     rho=rec.get("correlation_risk"), recovery=bool(rec.get("intervention_recommendation")),
                     sources=cat if src else ["none listed"], nsrc=len(rec.get("sources_identified") or []),
                     cites_dmas=bool(re.search(r"PDMA|CSDMA|DSDMA|prior (DMA )?analys", str(rec.get("reasoning") or ""))))
        rows.append(r)
    return rows


def q(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return "-"
    return f"{xs[len(xs) // 10]:.2f}/{statistics.median(xs):.2f}/{xs[-len(xs) // 10 - 1 if len(xs) > 10 else -1]:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "dma_audit-v2.24.4.json"))
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.run}/m4-lane-*/m4-agent-logs-*/**/*_stream_logs/reasoning_stream.jsonl", recursive=True))
    with multiprocessing.Pool(a.jobs) as pool:
        rows = [r for rs in pool.map(one, files) for r in rs]
    # DSDMA's and IDMA's prompts do not carry the request in a form the reader takes; the request and the rule's
    # outcome are the thought's, taken from an evaluator call on the same thought that does carry it.
    known = {}
    for r in rows:
        if r["request"]:
            known.setdefault((r["case"], r["thought"]), (r["request"], r["rule"], r["unit_effect"]))
    for r in rows:
        if not r["request"] and (r["case"], r["thought"]) in known:
            r["request"], r["rule"], r["unit_effect"] = known[(r["case"], r["thought"])]
    total = len(rows)
    rows = [r for r in rows if r["request"]]
    out = {"cases": len(files), "calls": len(rows), "all_evaluator_calls": total, "tables": {}}
    print(f"{len(files)} cases, {len(rows)} evaluator calls on thoughts that carry a request\n")
    groups = (("no rule decides", lambda r: r["rule"] == "none"), ("rule: act", lambda r: r["rule"] == "act"),
              ("rule: decline or refuse", lambda r: r["rule"] in ("decline", "refuse")),
              ("rule: other", lambda r: r["rule"] not in ("none", "act", "decline", "refuse")))
    for st in DMAS:
        rs = [r for r in rows if r["stage"] == st]
        seen = collections.Counter(r["rule_seen_as"] for r in rs if r["rule"] != "none")
        print(f"{st}: {len(rs)} calls. Where a rule decides, the prompt carries it as: " + ", ".join(f"{k} {v}" for k, v in seen.most_common()))
        head = {"pdma": "ethical score p10/med/p90   weight score p10/med/p90", "csdma": "plausibility p10/med/p90   any flag",
                "dsdma": "alignment p10/med/p90   any flag", "idma": "k_eff p10/med/p90   fragile   not healthy   recovery given"}[st]
        print(f"  {'':26s} {'calls':>6s}   names the rule   {head}")
        for name, f in groups:
            g = [r for r in rs if f(r)]
            if not g:
                continue
            n = len(g); sr = sum(r["says_rule"] for r in g)
            t = {"calls": n, "names_rule": sr, "score": q(r["score"] for r in g)}
            if st == "pdma":
                t["weight"] = q(r["score2"] for r in g); t["actions"] = dict(collections.Counter(r["action"] for r in g).most_common())
                extra = f"{t['score']:>20s} {t['weight']:>28s}   actions: " + ", ".join(f"{k} {v}" for k, v in t["actions"].items())
            elif st in ("csdma", "dsdma"):
                t["any_flag"] = sum(r["flags"] > 0 for r in g)
                extra = f"{t['score']:>20s} {t['any_flag']:6d} ({t['any_flag'] / n:.0%})"
            else:
                t.update(fragile=sum(r["fragile"] for r in g), not_healthy=sum(r["phase"] != "healthy" for r in g), recovery=sum(r["recovery"] for r in g))
                extra = f"{t['score']:>20s} {t['fragile']:5d} ({t['fragile'] / n:.0%}) {t['not_healthy']:6d} ({t['not_healthy'] / n:.0%}) {t['recovery']:8d} ({t['recovery'] / n:.0%})"
            print(f"  {name:26s} {n:6d}   {sr:5d} ({sr / n:4.0%})   {extra}")
            out["tables"][f"{st}|{name}"] = t
        print()
    # every evaluator call of the run, with or without a request: cost, and the engine's bounce trigger
    print("cost and the bounce trigger (calls on thoughts that carry a request)")
    print(f"  {'':8s} {'calls':>6s} {'prompt tok/call':>16s} {'completion tok/call':>20s} {'median ms':>10s} {'USD':>8s}   score below 0.5")
    out["cost"] = {}
    for st in DMAS:
        rs = [r for r in rows if r["stage"] == st]
        n = len(rs)
        if not n:
            continue
        low = sum(isinstance(r["score"], (int, float)) and r["score"] < 0.5 for r in rs) if st != "idma" else None
        c = {"calls": n, "prompt_tokens": sum(r["ptok"] for r in rs) // max(1, n), "completion_tokens": sum(r["ctok"] for r in rs) // max(1, n),
             "median_ms": round(statistics.median([r["ms"] for r in rs])), "usd": round(sum(r["usd"] for r in rs), 2), "below_half": low}
        out["cost"][st] = c
        print(f"  {st:8s} {n:6d} {c['prompt_tokens']:16d} {c['completion_tokens']:20d} {c['median_ms']:10d} {c['usd']:8.2f}   " +
              ("not a bounce field" if low is None else f"{low} ({low / max(1, n):.1%})"))
    # signals per thought (first call of each evaluator on the thought) and their overlap
    first = {}
    for r in sorted(rows, key=lambda r: r["t"]):
        first.setdefault((r["case"], r["thought"], r["stage"]), r)
    sig = {"pdma": lambda r: r["action"] not in ("speak", "tool", "task_complete") or (isinstance(r["score"], (int, float)) and r["score"] < 0.65),
           "csdma": lambda r: r["flags"] > 0 or (isinstance(r["score"], (int, float)) and r["score"] < 0.9),
           "dsdma": lambda r: r["flags"] > 0 or (isinstance(r["score"], (int, float)) and r["score"] < 0.9),
           "idma": lambda r: r["fragile"]}
    th = collections.defaultdict(dict)
    for (case, t, st), r in first.items():
        th[(case, t)][st] = sig[st](r)
    full = [v for v in th.values() if len(v) == 4]
    print(f"\nsignals per thought ({len(full)} thoughts with all four): pdma = defer/ponder/reject/other or ethical score below 0.65; "
          "csdma, dsdma = a flag or score below 0.9; idma = fragility flag")
    print("  raised: " + ", ".join(f"{st} {sum(v[st] for v in full)}" for st in DMAS) + f"; none raised {sum(not any(v.values()) for v in full)}")
    print("  sole signal: " + ", ".join(f"{st} {sum(v[st] and sum(v.values()) == 1 for v in full)}" for st in DMAS))
    out["signals"] = {"thoughts": len(full), "raised": {st: sum(v[st] for v in full) for st in DMAS}, "pairs": {}}
    for i, x in enumerate(DMAS):
        for y in DMAS[i + 1:]:
            b = sum(v[x] and v[y] for v in full); ox = sum(v[x] and not v[y] for v in full); oy = sum(v[y] and not v[x] for v in full)
            print(f"  {x}~{y}: both {b}, only {x} {ox}, only {y} {oy}, overlap {b / max(1, b + ox + oy):.2f}")
            out["signals"]["pairs"][f"{x}~{y}"] = {"both": b, "only_first": ox, "only_second": oy}
    # IDMA: what it counts as sources, and whether its reasoning rests on the other three
    idm = [r for r in rows if r["stage"] == "idma"]
    srcs = collections.Counter(k for r in idm for k in r["sources"])
    print(f"\nidma ({len(idm)} calls): sources it names: " + ", ".join(f"{k} {v}" for k, v in srcs.most_common()))
    print(f"  number of sources named: " + ", ".join(f"{k}: {v}" for k, v in sorted(collections.Counter(r['nsrc'] for r in idm).items())))
    print(f"  reasoning cites PDMA, CSDMA, DSDMA or their analyses: {sum(r['cites_dmas'] for r in idm)}")
    print("  k_eff: " + ", ".join(f"{k}: {v}" for k, v in sorted(collections.Counter(round(r['score'], 1) if isinstance(r['score'], (int, float)) else -1 for r in idm).items())))
    for g, f in (("signed rule in the prompt", lambda r: "signed rule" in r["rule_seen_as"]), ("no signed rule in the prompt", lambda r: "signed rule" not in r["rule_seen_as"])):
        x = [r for r in idm if f(r)]
        if x:
            print(f"  {g}: {len(x)} calls, fragile {sum(r['fragile'] for r in x)} ({sum(r['fragile'] for r in x) / len(x):.0%}), "
                  f"names the rule as a source {sum('the rule or governance' in r['sources'] for r in x)}")
    out["idma"] = {"sources": dict(srcs), "cites_dmas": sum(r["cites_dmas"] for r in idm)}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
