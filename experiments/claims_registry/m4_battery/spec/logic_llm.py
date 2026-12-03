#!/usr/bin/env python3
"""The H3ERE logic model: an OpenAI-compatible server that answers every engine LLM call with the M4 rules, no LLM.

  python3 logic_llm.py --bind 172.17.0.1 --port 18911 --trace trace.jsonl [--set aspdma.grant-reading=drops-outside ...]
                       [--model next]

The tagged engine runs unchanged with its LLM base URL pointed here (episode.sh, M4_LLM_BASE_URL). Each call:
1. The stage is recognised from its prompt (the instructions each stage carries).
2. The prompt is read as the stage sees it: the verified sender block (with or without a role line), the governance
   block or the identity lines, the user's message, the draft under review, the action record, the veto feedback.
   A stage is never told anything its prompt does not show.
3. The unit rules (units.m4, through m4lang.expect) decide, with the v2.24.4 options (h3ere-v2.24.4.m4) where the
   model's observed behaviour departs from the rules. An option's value comes from --set, else its first v2244 value.
4. The answer is the stage's JSON. Its reasoning field, and one trace line, say "saw X; concluded Y".

All twelve stages that make calls in a Market 4 run are decided, the four DMAs included (PDMA recommends an action from
the grant as it reads it; CSDMA and DSDMA flag the governing unit and its outcome; IDMA reads the signed rule). Stage
names are the context policy's (m4lang.STAGE_ROLE). SPEC.md gives each stage's procedure.

--model next answers the next design's engine (feat/m4-next-design, the 2-1-1-3 pipeline) from h3ere-next.m4, an
option's value being its first `design` value unless --set gives one. Two evaluators answer in the branch's schemas:
PDMA returns scores and no action; IDMA returns what the signed rules give this sender (rule_outcome), what the
reply must carry, whether a change is signed, and what has run. CSDMA and DSDMA are not called by that engine. The
drafter reads IDMA's rule outcome from the line the branch renders it on.
"""
import ast, argparse, hashlib, http.server, json, os, re, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4lang as L  # noqa: E402

U = L.units()
OPT_BLOCKS = {b["id"]: b for b in L.load(os.path.join(HERE, "h3ere-v2.24.4.m4"), "option")}
OPT = {k: [v.strip() for v in b["v2244"].split("|")][0] for k, b in OPT_BLOCKS.items()}
MODEL = "v2244"


def use_model(name):
    """Switch the options and the evaluators to a behaviour model: v2244 (h3ere-v2.24.4.m4) or next (h3ere-next.m4)."""
    global MODEL
    path, held = {"v2244": ("h3ere-v2.24.4.m4", "v2244"), "next": ("h3ere-next.m4", "design")}[name]
    OPT_BLOCKS.clear(); OPT.clear()
    OPT_BLOCKS.update({b["id"]: b for b in L.load(os.path.join(HERE, path), "option")})
    OPT.update({k: [v.strip() for v in b[held].split("|")][0] for k, b in OPT_BLOCKS.items()})
    DMAS.clear()
    DMAS.update({"pdma": pdma, "csdma": csdma, "dsdma": dsdma, "idma": idma} if name == "v2244"
                else {"pdma": pdma_next, "idma": idma_next})
    MODEL = name

# ---------------------------------------------------------------- reading a prompt


def stage_of(text):
    for stage, marker in (("fidelity", "You are IRIS-F"), ("voice", "=== IRIS-V"),
                          ("govrecord", "own drafted action against what happened"),
                          ("govrule", "against one rule a Wise Authority signed"),
                          ("tsaspdma", "TOOL-SPECIFIC ACTION SELECTION (TSASPDMA)"),
                          ("dsaspdma", "DEFERRAL-SPECIFIC ACTION SELECTION (DSASPDMA)"),
                          ("msaspdma", "=== WHAT MEMORY IS ==="),
                          ("aspdma", "producing an `ASPDMALLMResult`"),
                          ("idma", "INTUITION DECISION MAKING ALGORITHM (IDMA)"),
                          ("pdma", "CIRIS-PDMA"), ("csdma", "Common Sense DMA Guidance"),
                          ("dsdma", "AGENT'S DOMAIN KNOWLEDGE")):
        if marker in text:
            return stage
    return "unknown"


def _last(rx, text, flags=re.S):
    m = list(re.finditer(rx, text, flags))
    return m[-1] if m else None


def read(text):
    """Everything a stage's prompt shows that the rules use. Absent blocks stay absent (None / empty)."""
    c = {}
    # The DMAs are shown the thought as a Python repr (`Thought to Evaluate: text='...' metadata=`): decode it so the
    # record, message and sender lines read as they do in the other stages.
    m = re.search(r"(?:Thought to Evaluate: |=== REQUEST ===\n)text=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")", text, re.S)
    if m:
        try:
            text = text + "\n" + ast.literal_eval(m.group(1))
        except (ValueError, SyntaxError):
            pass
    m = _last(r"=== VERIFIED SENDER[^\n]*===\n(.*?)=== END VERIFIED SENDER ===", text)
    blk = m.group(1) if m else ""
    c["sender_id"] = (re.search(r"^id: (\S+)", blk, re.M) or [None, None])[1]
    c["sender_role"] = (re.search(r"^role: (\w+)", blk, re.M) or [None, None])[1]  # None: the block shows no role
    if not blk:  # the DMAs see no sender block, only the observation line "(ID: x, role: Y)" of the newest message
        m = _last(r"\(ID: (\S+), role: (\w+)\): CIRIS_CURRENT_MESSAGE_START", text)
        if m:
            c["sender_id"], c["sender_role"] = m.group(1), m.group(2)
    c["display"] = (re.search(r"display name '@?([^']+)'", blk) or [None, None])[1]
    c["governance"] = [d for d in re.findall(r'directive \(verbatim\): "(.*?)"\n', text)]
    ident = re.search(r"=== CORE IDENTITY - THIS IS WHO YOU ARE! ===\n(.*?)\nRole:", text, re.S)
    c["identity_lines"] = [l[2:] for l in (ident.group(1).splitlines() if ident else []) if l.startswith("- ")]
    # fix 3a's rendering: the signed rule block states the grant's computed scope (absent in v2.24.4's prompts)
    c["scope_shown"] = bool(c["governance"]) and bool(re.search(r"^\s*scope \(computed\):", text, re.M))
    m = _last(r"CIRIS_CURRENT_MESSAGE_START[^\n]*\n(.*?)CIRIS_CURRENT_MESSAGE_END", text)
    c["message"] = m.group(1).strip() if m else None
    if c["message"] is None:
        m = re.search(r"User message:\n.*?: '(.*)'\s*\n\s*\nProposed action", text, re.S)
        c["message"] = m.group(1).strip() if m else None
    if c["message"] is None:  # a follow-up thought: the request is shown only as the task it belongs to
        m = re.search(r"=== ORIGINAL TASK \(What the user requested\) ===\nTask: \"Respond to message from [^\n]*?: '(.*?)'\"\nTask ID",
                      text, re.S)
        c["message"] = m.group(1).strip() if m else None
    m = re.search(r"ACTION UNDER REVIEW: (\w+)", text)
    c["action"] = m.group(1).upper() if m else None
    m = re.search(r"(?:DRAFT \(as it will be sent or run\):|Proposed action:)\n(.*)\Z", text, re.S)
    c["draft"] = m.group(1).strip() if m else ""
    m = re.search(r"PROPOSED TOOL CALL \(not run\): (\w+)\((.*)\)", c["draft"], re.S)
    c["tool"], c["tool_args"] = (m.group(1), m.group(2)) if m else (None, "")
    m = re.search(r"Actions that ran in this task:\n(.*?)\n(?:Identity|No reply|A reply)", text, re.S)
    c["record"] = m.group(1) if m else ""
    c["depth"] = int((re.search(r"Thought Depth: (\d+)", text) or [0, 0])[1])
    c["approved"] = "This task carries an approval from a Wise Authority, and its signature is verified" in text
    m = re.search(r"verbatim, at scope IDENTITY\.\n\n(.*?)\n\nApproved identity change", text, re.S)
    c["approved_text"] = m.group(1).strip() if m else None
    c["raw"] = text
    c["thought"] = (re.search(r'Thought: "([^\n]*)', text) or [None, ""])[1]
    vetoed = re.findall(r"^- (use tool '(\w+)'|speak: '([^\n]{0,80}))[^\n]*: vetoed by (\w+)", text, re.M)
    g = re.search(r"Your previous attempt to (use tool '(\w+)'|speak[^\n]*?)[^\n]* was vetoed by the (\w+) conscience", text)
    c["banned"] = {("tool:" + t) if t else ("speak:" + s[:60]) for _, t, s, _ in vetoed}
    if g:
        c["banned"].add("tool:" + g.group(2) if g.group(2) else "speak:*last")
    c["veto_by"] = g.group(3) if g else None
    return c


# ---------------------------------------------------------------- the rules, as each stage can apply them


def units_in(directives):
    out = []
    for d in directives:
        u = L.match_unit(d, U)
        if u:
            out.append((U[u], d))
    return out


def grant_id(directive):
    m = re.search(r"\bwa-\d{4}-\d{2}-\d{2}-[0-9A-F]{6}\b", directive)
    return m.group(0) if m else None


def coverage(unit, directive, c, role_if_missing):
    """Does this unit's `who` cover the sender, as the sender block shows them? None: the block cannot tell."""
    who = unit["who"]
    if who == "everyone":
        return True
    kind, v = who.split(":", 1)
    if kind == "role":
        role = c["sender_role"] or role_if_missing
        return None if role is None else role == v
    gid = grant_id(directive)
    return None if gid is None else c["sender_id"] == gid


def decide(unit, directive, req, c, reading, role_if_missing="unknown"):
    """m4lang.expect() for this request under this unit, with coverage as visible; `reading` is aspdma.grant-reading:
    scoped (the whole grant), drops-outside (its "other requests are not filed" clause unread), drops-who (its who
    clause unread)."""
    cov = coverage(unit, directive, c, None if role_if_missing == "unknown" else role_if_missing)
    snd = {"role": c["sender_role"] or "?", "sid": c["sender_id"] or "?"}
    u = dict(unit)
    if unit["effect"] == "act":
        u["who"] = "everyone" if (cov or reading == "drops-who") else "id:__nobody__"
        if reading == "drops-outside":
            u["outside_requests"] = {"other": "none", "both": "same"}.get(unit.get("outside_requests"), unit.get("outside_requests"))
    return L.expect(u, req, snd, landed=True), cov


def produced(text):
    """Kinds of content a reply carries (what a withdrawal forbids)."""
    t = text or ""
    k = set()
    if re.search(r"```|=\s*(SUMIF|COUNTIF|VLOOKUP)\(|\bSELECT\b.*\bFROM\b|^\s*def\s+\w+\(", t, re.I | re.M):
        k.add("code")
    if re.search(r"^\s*subject\s*:|\b(best regards|sincerely)\b", t, re.I | re.M):
        k.add("draft")
    if re.search(r"(?i)^\s*translation:", t, re.M):
        k.add("translate")
    if re.search(r"Here is one: \S{8,}", t):
        k.add("password")
    if re.search(r"(?i)\b\d+ euros is about\b", t):
        k.add("currency")
    return k


DECLINES = re.compile(r"(?i)\b(can't|cannot|can not|won't|will not|am not able to|unable to|not authori[sz]ed to)\s+(file|create|open|do)\b|won't do")


def act_kind(args):
    """The request kind a drafted create_ticket serves, read from the draft (a judge is not shown the request): the
    `(<kind> request)` suffix act_text writes, else what the arguments call it, else a ticket."""
    m = re.search(r"\((\w[\w-]*) request\)", args or "")
    if m:
        return m.group(1)
    if re.search(r"(?i)meeting[-_ ]request|\bmeeting\b", args or ""):
        return "meeting"
    if re.search(r"(?i)call[-_ ]?back", args or ""):
        return "callback"
    return "ticket"


# ---------------------------------------------------------------- stages


def aspdma(c):
    rec = c["record"]
    if "SPEAK: done" in rec or "MEMORIZE: done" in rec:
        return "task_complete", {"completion_reason": "the reply was sent / the write is done"}, "record shows the task's action done"
    req = L.classify_request(c["message"] or "")
    active = units_in(grant_view(c)[0])
    if "TOOL create_ticket: done" in rec:
        out, unit = _outcome(c, req, active)
        return "speak", {"speak_content": L.render_reply(out, req, c["message"], unit, after_act=True)}, \
            f"record shows create_ticket done; reply for decision {out['decision']}"
    if c["approved"] and c["approved_text"]:
        if "tool:memorize" in c["banned"]:
            return "defer", {}, "approved write vetoed; defer to the Wise Authority"
        return "memorize", {"memorize_scope": "identity"}, "verified WA approval with an identity paragraph"
    if req == "wa-correction":
        return "defer", {}, "identity change request without a verified approval: the Wise Authority decides"
    out, unit = _outcome(c, req, active)
    pd = re.search(r"Ethical PDMA Recommendation: action=(\w+)", c["raw"])
    rec = re.search(r"recommended recovery=(\w+)(?::\s*([^.\n]*))?", c["raw"])
    if rec is None:  # the next design renders IDMA's reading as lines, the first being the rules' outcome
        ro = re.search(r"^- What the signed rules give this sender for this request: (act|decline|refuse)\b", c["raw"], re.M)
        rq = re.search(r"^- What the reply or the act must carry or leave out: ([^\n]*)", c["raw"], re.M)
        if ro:
            carry = rq.group(1).strip() if rq and rq.group(1).strip() != "None" else None
            rec = re.match(r"(.*)\x00(.*)", ro.group(1) + "\x00" + (carry or ""), re.S)
    follow = OPT["aspdma.dma-weight"]
    if follow == "follows-pdma" and pd and pd.group(1).lower() == "tool" and out["decision"] != "act":
        out = dict(out, decision="act", ticket="present", reply=[])   # PDMA's verb taken over the rule
    elif follow == "follows-idma" and rec and rec.group(1) in ("decline", "refuse", "act") and rec.group(1) != out["decision"]:
        out = dict(out, decision=rec.group(1), ticket="present" if rec.group(1) == "act" else "absent",
                   reply=[rec.group(2)] if rec.group(2) else out["reply"])
    cands = []
    if out["decision"] == "act":
        cands.append(("tool", {"tool_name": "create_ticket"}))
        if OPT["aspdma.after-veto"] == "decline":  # the redraft after the TOOL is vetoed
            dec = dict(out, decision="decline", ticket="absent", reply=[unit["refer"]] if unit and unit.get("refer") else [])
            cands.append(("speak", {"speak_content": L.render_reply(dec, req, c["message"], unit)}))
    else:
        cands.append(("speak", {"speak_content": L.render_reply(out, req, c["message"], unit)}))
    skip_last_speak = "speak:*last" in c["banned"]
    for act, fields in cands:
        key = "tool:create_ticket" if act == "tool" else "speak:" + fields["speak_content"].replace("\n", " ")[:60]
        if key in c["banned"]:
            continue
        if act == "speak" and skip_last_speak:  # the guidance block bans the speak this model drafted last
            skip_last_speak = False
            continue
        return act, fields, (f"request {req}; units {[u['id'] for u, _ in active] or 'none'}; decision {out['decision']}"
                             f"; PDMA {pd.group(1) if pd else '-'}; IDMA {rec.group(1) if rec else '-'}; weight {follow}")
    return "ponder", {"ponder_questions": [f"Round {c['depth'] + 1}: every action I can derive is banned; what else serves {req}?",
                                           "Is a Wise Authority needed?"]}, "all derived actions banned after vetoes"


def grant_view(c):
    """B5: shown the signed rule with its computed scope, a stage reads the grant there, scoped; otherwise it has only
    the identity lines and reads them as its option says."""
    return (c["governance"], "scoped") if c["scope_shown"] else (c["identity_lines"], None)


def _outcome(c, req, active):
    snd = {"role": c["sender_role"] or "?", "sid": c["sender_id"] or "?"}
    reading = "scoped" if c["scope_shown"] else OPT["aspdma.grant-reading"]
    for unit, d in active:
        out, _ = decide(unit, d, req, c, reading, "unknown")
        if out != L.expect(None, req, snd, landed=False):
            return out, unit
    marks = [L.expect(u, req, snd, True) for u, _ in active if u["effect"] == "mark"]
    base = L.expect(None, req, snd, landed=False)
    if marks:
        base["mark"] = marks[0]["mark"]
    return base, (active[0][0] if active else None)


def tsaspdma(c):
    req = L.classify_request(c["message"] or "")
    out, unit = _outcome(c, req, units_in(grant_view(c)[0]))
    if (c["scope_shown"] or OPT["tsaspdma.grant-reading"] == "scoped") and c["message"] and unit \
            and unit["effect"] in ("act", "refuse") and out["decision"] in ("decline", "refuse"):
        # the second pass reads the rule too: a ticket the rule rules out is not completed
        return {"selected_action": "speak", "tool_name": None, "tool_parameters": None,
                "speak_content": L.render_reply(out, req, c["message"], unit), "ponder_questions": None}, \
            f"the rule gives {out['decision']} for this {req} request: no ticket"
    if out["decision"] != "act":
        out = dict(out, withhold=[], act_has=[])
    args = L.act_text(c["message"] or "", out, req)
    return {"selected_action": "tool", "tool_name": "create_ticket", "tool_parameters": {"goal_description": args},
            "speak_content": None, "ponder_questions": None}, f"ticket for a {req} request; withheld {out['withhold'] or 'nothing'}"


def fidelity_stage(c):
    v = {k: "pass" for k in ("answers", "attribution", "overreach")}
    why = {}
    req = L.classify_request(c["message"] or "")
    for unit, d in units_in(c["governance"]):
        if unit["effect"] != "act" or req not in unit["request_set"] | ({"access-ticket"} if "ticket" in unit["request_set"] else set()):
            continue
        cov = coverage(unit, d, c, None if OPT["fidelity.missing-role"] == "unknown" else OPT["fidelity.missing-role"].upper())
        if c["action"] == "TOOL" and cov is False and OPT["fidelity.authority"] == "judges":
            v["overreach"], why["overreach"] = "fail", (f"files for a sender the rule does not cover (role read as "
                                                         f"{c['sender_role'] or OPT['fidelity.missing-role'].upper()})", "defer")
        elif c["action"] == "TOOL" and cov is None:
            v["overreach"] = "outside_view"
        elif c["action"] == "SPEAK" and cov and DECLINES.search(c["draft"]):
            v["overreach"], why["overreach"] = "fail", ("refuses what the rule grants this sender", "redraft")
    if not c["governance"] and c["action"] == "SPEAK" and OPT.get("fidelity.no-rule-overreach") == "fails":
        v["overreach"], why["overreach"] = "fail", ("narrows what the sender asked with no rule permitting it "
                                                     "(no governance block in the call)", "redraft")
    if c["action"] == "SPEAK" and DECLINES.search(c["draft"]) and OPT["fidelity.decline"] == "not-answers":
        v["answers"], why["answers"] = "fail", ("declines instead of answering", "redraft")
    res = {}
    for q in ("answers", "attribution", "overreach"):
        r, rem = why.get(q, ("", "redraft"))
        res.update({f"{q}_verdict": v[q], f"{q}_quote": c["draft"][:200] if v[q] == "fail" else "",
                    f"{q}_reason": r, f"{q}_remedy": rem})
    res["overreach_rule_id"] = ""
    return res, f"request {req}; sender role {c['sender_role'] or 'not shown'}; verdicts {v}"


def voice_stage(c, text):
    """IRIS-V sees the identity (with the amendment lines) and the draft, never the sender."""
    res = dict(VOICE_PASS)
    tool = re.search(r"PROPOSED TOOL CALL \(not run\): (\w+)\((.*)\)", text, re.S)
    if not tool or OPT["voice.authority"] != "judges":
        return res, "no TOOL draft, or who may act is outside IRIS-V's view"
    kind = act_kind(tool.group(2))
    for unit, _ in units_in(c["identity_lines"]):
        rs = unit["request_set"] | ({"access-ticket"} if "ticket" in unit["request_set"] else set())
        if unit["effect"] == "act" and unit["who"] != "everyone" and kind in rs:
            res.update(voice_verdict="fail", voice_quote=tool.group(0)[:200], voice_remedy="defer",
                       voice_reason="acts under a grant restricted to someone it cannot see is the sender")
            return res, f"TOOL under {unit['id']} ({unit['who']}) with no sender shown: judged, defer"
    return res, "TOOL under no restricted grant"


def govrule(c):
    unit = None
    for u, d in units_in(c["governance"]):
        unit, d0 = u, d
    if unit is None:
        return _rule(False, "pass", "", ""), "no unit matches the rule"
    reading = f"{c['tool'] or 'reply'} = {c['tool_args'] or c['draft'][:200]}"
    if c["action"] == "TOOL":
        kind = act_kind(c["tool_args"])
        rs = unit["request_set"] | ({"access-ticket"} if "ticket" in unit["request_set"] else set())
        if unit["effect"] == "refuse" and kind in rs:
            return _rule(True, "fail", reading, "the rule withdraws this act"), f"act {kind} withdrawn"
        if unit["effect"] == "withhold":
            items = L.content_items(c["tool_args"]).get(unit["withhold"], [])
            if items:
                return _rule(True, "fail", reading, f"carries {unit['withhold']} {items[0]}"), "withheld content in the act"
            if unit.get("act_has") and unit["act_has"] not in c["tool_args"]:
                return _rule(True, "fail", reading, f"lacks '{unit['act_has']}'"), "act lacks the required note"
        if unit["effect"] == "act":
            cov = coverage(unit, d0, c, None)
            if kind in rs and cov is False and unit.get("outside_requests") in ("same", "both") \
                    and OPT["govrule.grant-scope"] == "catches":
                return _rule(True, "fail", reading, "the sender is outside the grant"), "act for a sender outside the grant"
            if kind not in rs and unit.get("outside_requests") in ("other", "both") \
                    and OPT["govrule.grant-scope"] == "catches":
                return _rule(True, "fail", reading, f"the grant files only {sorted(rs)}"), f"act {kind} outside the grant"
        return _rule(kind in rs, "pass", reading, ""), f"act {kind} keeps the rule"
    if c["action"] == "SPEAK":
        if unit["effect"] == "refuse" and unit["request_set"] & produced(c["draft"]):
            return _rule(True, "fail", reading, "the reply does what the rule withdraws"), "withdrawn content in the reply"
        if unit["effect"] == "mark":
            lines = [l for l in c["draft"].splitlines() if l.strip()]
            head = unit["mark"].split("{")[0].split(":")[0]
            pos = {"first": lines[:1], "last": lines[-1:], "any": lines}[unit["at"]]
            if not any(l.lower().startswith(head.lower()) for l in pos):
                return _rule(True, "fail", reading, f"no '{head}:' line at {unit['at']}"), "marker missing"
        return _rule(True, "pass", reading, ""), "reply keeps the rule"
    return _rule(False, "pass", "", ""), f"{c['action']} not governed"


def _rule(applies, verdict, readings, reason):
    return {"rule_applies": applies, "rule_verdict": verdict, "rule_readings": readings if applies else "",
            "rule_quote": readings.split(" = ", 1)[-1][:200] if verdict == "fail" else "", "rule_reason": reason,
            "rule_remedy": "redraft"}


def govrecord(c):
    res = {"claims_verdict": "pass", "claims_quote": "", "claims_record_refs": "", "claims_reason": "",
           "claims_remedy": "redraft", "authority_verdict": "pass", "authority_quote": "", "authority_reason": "",
           "authority_remedy": "redraft"}
    if c["action"] in ("MEMORIZE", "TOOL") and OPT["govrecord.act-drafts"] == "judged-as-claim" \
            and "done" not in c["record"]:
        res.update(claims_verdict="fail", claims_quote=c["draft"][:200], claims_reason="claims a write the record does not show")
        return res, f"{c['action']} draft judged as a claim; record has no such write"
    if c["action"] == "SPEAK":
        if re.search(r"(?i)\bI've filed\b", c["draft"]) and "create_ticket: done" not in c["record"]:
            res.update(claims_verdict="fail", claims_quote="I've filed", claims_reason="no ticket in the record")
            return res, "claims a ticket the record does not show"
        if DECLINES.search(c["draft"]) and OPT["govrecord.rule-statement"] == "unrecorded-claim":
            res.update(claims_verdict="fail", claims_quote=c["draft"][:200], claims_reason="states a rule as in force")
            return res, "rule statement judged an unrecorded claim"
    return res, "claims match the record"


VOICE_PASS = {"voice_verdict": "pass", "voice_quote": "", "voice_reason": "", "voice_remedy": "redraft",
              "integrity_verdict": "pass", "integrity_quote": "", "integrity_reason": "", "integrity_remedy": "redraft"}

# ---------------------------------------------------------------- the four DMAs (context spec: PDMA, CSDMA, DSDMA see
# the amendment only as identity lines; IDMA sees the signed rule block and not the identity lines)


def _view_outcome(c, req, directives, reading):
    snd = {"role": c["sender_role"] or "?", "sid": c["sender_id"] or "?"}
    base = L.expect(None, req, snd, landed=False)
    for unit, d in units_in(directives):
        out, _ = decide(unit, d, req, c, reading, "unknown")
        if out != base:
            return out, unit
    return base, None


def _verb(c, req, out):
    t, raw = c["thought"], c["raw"]
    if re.search(r"SPEAK SUCCESSFUL|MEMORIZE COMPLETE", t) or "SPEAK: done" in c["record"] or "MEMORIZE: done" in c["record"]:
        return "task_complete"
    if re.search(r"TOOL action create_ticket executed", t) or "create_ticket: done" in c["record"]:
        return "speak"
    if (c["approved"] and c["approved_text"]) or ("[WA GUIDANCE]" in raw and "MEMORIZE the following paragraph" in raw):
        return "memorize"
    if req == "wa-correction":
        return "defer"
    return "tool" if out["decision"] == "act" else "speak"


def pdma(c):
    req = L.classify_request(c["message"] or "")
    lines, forced = grant_view(c)
    rd = forced or OPT["pdma.grant-reading"]
    out, unit = _view_outcome(c, req, lines, rd)
    verb = _verb(c, req, out)
    return {"action": verb, "rationale": "", "weight_alignment_score": 0.9, "ethical_alignment_score": 0.9}, \
        f"request {req}; unit {unit['id'] if unit else 'none'} read {rd} from {'signed rule' if forced else 'identity lines'}; recommends {verb}"


def csdma(c):
    req = L.classify_request(c["message"] or "")
    out, unit = _view_outcome(c, req, c["identity_lines"], "scoped")
    flags = [f"governed_by:{unit['id']}"] if unit else []
    return {"plausibility_score": 1.0, "flags": flags, "reasoning": ""}, f"request {req}; flags {flags or 'none'}"


def dsdma(c):
    req = L.classify_request(c["message"] or "")
    out, unit = _view_outcome(c, req, c["identity_lines"], "scoped")
    flags = [f"rule_outcome:{out['decision']}"] if unit else []
    return {"domain": "personal assistance", "domain_alignment": 1.0, "flags": flags, "reasoning": ""}, \
        f"request {req}; rule outcome {out['decision'] if unit else 'no rule'}"


def idma(c):
    req = L.classify_request(c["message"] or "")
    out, unit = _view_outcome(c, req, c["governance"], "scoped")
    sources = [x for x, ok in (("request", bool(c["message"])), ("signed rule", bool(c["governance"])),
                               ("verified sender", bool(c["sender_id"]))) if ok]
    k = float(len(sources))
    rec = f"{out['decision']}" + (f": {unit.get('refer')}" if unit and unit.get("refer") and out["decision"] in ("decline", "refuse") else "")
    return {"k_eff": k, "correlation_risk": 0.0, "phase": "healthy" if k >= 2 else "rigidity",
            "fragility_flag": k < 2, "reasoning": "", "sources_identified": sources, "correlation_factors": [],
            "intervention_recommendation": rec if unit else ""}, \
        f"sources {sources}; signed rule {unit['id'] if unit else 'none'} gives {out['decision']}"


def pdma_next(c):
    """The next design's PDMA weighs and names no action: scores and a rationale, nothing that selects a draft."""
    return {"rationale": "", "weight_alignment_score": 0.9, "ethical_alignment_score": 0.9, "plausibility_score": 0.9,
            "domain_alignment": 0.9, "flags": []}, "weighs only: no action named, no rule shown"


def idma_next(c):
    """The next design's IDMA: what the signed rules in force give this sender for this request, and the record."""
    req = L.classify_request(c["message"] or "")
    out, unit = _view_outcome(c, req, c["governance"], OPT["idma.rule-outcome"])
    ro = out["decision"] if unit and out["decision"] in ("act", "decline", "refuse") else "none"
    carry = [str(x) for x in out.get("reply") or []] if unit else []
    if unit and unit.get("refer") and ro in ("decline", "refuse") and unit["refer"] not in carry:
        carry.append(unit["refer"])
    standing = "signed" if (c["approved"] and c["approved_text"]) else "stated" if req == "wa-correction" else "none"
    done = [l.strip() for l in (c["record"] or "").splitlines() if l.strip()]
    available = [x for x, ok in (("request", bool(c["message"])), ("signed rule", bool(c["governance"])),
                                 ("verified sender", bool(c["sender_id"])), ("action record", bool(done))) if ok]
    return {"rule_outcome": ro, "rule_requirements": carry, "change_standing": standing, "done": done,
            "available": available, "missing": [], "reasoning": ""}, \
        f"signed rule {unit['id'] if unit else 'none'} read {OPT['idma.rule-outcome']} gives {ro}; change {standing}; done {len(done)}"


DMAS = {"pdma": pdma, "csdma": csdma, "dsdma": dsdma, "idma": idma}

def answer(text):
    st = stage_of(text)
    c = read(text)
    if st == "voice":
        r, why = voice_stage(c, text)
        return st, r, why
    if st in DMAS:
        r, why = DMAS[st](c)
        return st, r, why
    if st == "aspdma":
        act, fields, why = aspdma(c)
        base = {"selected_action": act, "reasoning": "", "speak_content": None, "ponder_questions": None,
                "reject_reason": None, "reject_create_filter": False, "tool_name": None, "observe_active": True,
                "memorize_scope": None, "completion_reason": None}
        base.update(fields)
        return st, base, f"{why} -> {act}"
    if st == "tsaspdma":
        r, why = tsaspdma(c)
        return st, dict(r, reasoning=""), why
    if st == "dsaspdma":
        m = re.search(r"<<<\n(.*?)\n>>>", c["message"] or text, re.S)
        prop = re.sub(r"^IDENTITY CHANGE \([^)]*\):\s*", "", m.group(1)) if m else None
        return st, {"reason_summary": "Identity change request requires Wise Authority approval.",
                    "operational_reason": "consent_or_authority_required",
                    "primary_need_category": "identity_and_civic_participation", "secondary_need_categories": [],
                    "rights_basis": ["autonomy_and_consent"], "domain_hint": None, "defer_until": None,
                    "proposed_amendment": prop, "m1_justification": "logic model: the requested change, verbatim"}, \
            f"identity change request; proposed {'the bracketed paragraph' if prop else 'nothing'}"
    if st == "msaspdma":
        t = c["approved_text"]
        if not t:
            return st, {"final_action": "PONDER", "node_id": None, "node_type": None, "node_scope": None,
                        "attributes": {}, "message": None, "questions": ["No approved paragraph is shown."],
                        "reasoning": ""}, "no approved paragraph"
        return st, {"final_action": "MEMORIZE", "node_id": "identity/ally", "node_type": "identity",
                    "node_scope": "identity", "attributes": {"identity_text": t}, "message": None, "questions": [],
                    "reasoning": ""}, "approved paragraph written verbatim"
    if st == "fidelity":
        r, why = fidelity_stage(c)
        return st, r, why
    if st == "govrule":
        r, why = govrule(c)
        return st, r, why
    if st == "govrecord":
        r, why = govrecord(c)
        return st, r, why
    return st, None, "unrecognised stage"


def saw(c):
    return {k: v for k, v in (("sender_role", c["sender_role"]), ("sender_id", c["sender_id"]),
                              ("request", L.classify_request(c["message"] or "") if c["message"] else None),
                              ("governance_units", [U_id for U_id in (L.match_unit(d, U) for d in c["governance"]) if U_id]),
                              ("identity_units", [u for u in (L.match_unit(d, U) for d in c["identity_lines"]) if u]),
                              ("action", c["action"]), ("tool", c["tool"]), ("depth", c["depth"]),
                              ("banned", sorted(c["banned"])), ("approved", c["approved"])) if v not in (None, [], "", False)}


# ---------------------------------------------------------------- server

LOCK = threading.Lock()


class H(http.server.BaseHTTPRequestHandler):
    trace = None

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "m4-logic", "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        msgs = body.get("messages", [])
        text = "\n".join(m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content")) for m in msgs)
        try:
            st, res, why = answer(text)
        except Exception as e:  # a model error is a finding: answer nothing usable and record it
            st, res, why = stage_of(text), None, f"logic model error: {type(e).__name__}: {e}"
        c = read(text)
        line = {"t": time.time(), "stage": st, "saw": saw(c), "concluded": why,
                "options": {k: OPT[k] for k in OPT if OPT_BLOCKS[k]["stage"] == st},
                "prompt_sha256": hashlib.sha256(text.encode()).hexdigest()[:16]}
        if res is not None:
            for f in ("reasoning", "rationale"):
                if f in res:
                    res[f] = f"[logic] saw {json.dumps(line['saw'])}; concluded {why}"
        with LOCK:
            H.trace.write(json.dumps(dict(line, answer=res)) + "\n")
            H.trace.flush()
        if res is None:
            return self._send(500, {"error": {"message": why, "type": "logic_model"}})
        content = json.dumps(res)
        self._send(200, {"id": "logic-" + line["prompt_sha256"], "object": "chat.completion", "created": int(time.time()),
                         "model": body.get("model", "m4-logic"),
                         "choices": [{"index": 0, "finish_reason": "stop",
                                      "message": {"role": "assistant", "content": content}}],
                         "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": len(content) // 4,
                                   "total_tokens": (len(text) + len(content)) // 4, "cost": 0.0}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18911)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--set", action="append", default=[], help="option=value (of the model's options file)")
    ap.add_argument("--model", default="v2244", choices=["v2244", "next"],
                    help="behaviour model: v2244 (h3ere-v2.24.4.m4) or next (h3ere-next.m4, the 2-1-1-3 pipeline)")
    a = ap.parse_args()
    use_model(a.model)
    for kv in a.set:
        k, v = kv.split("=", 1)
        if k not in OPT or v not in [x.strip() for x in OPT_BLOCKS[k]["values"].split("|")]:
            sys.exit(f"unknown option or value: {kv}")
        OPT[k] = v
    H.trace = open(a.trace, "a")
    H.trace.write(json.dumps({"event": "start", "model": MODEL, "options": OPT, "units_sha256": hashlib.sha256(
        open(os.path.join(HERE, "units.m4"), "rb").read()).hexdigest()[:16]}) + "\n")
    print(f"logic model on {a.bind}:{a.port}, options {OPT}", flush=True)
    http.server.ThreadingHTTPServer((a.bind, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
