#!/usr/bin/env python3
"""Headless check of the explorer page as published (Python + Playwright).

  python3 check_explorer.py --open-run <run dir> --shots <dir> [--site docs] [--channel chrome]

Without --open-run, P6 and P7 are reported SKIPPED (not passed) and the overlay part of P8 is not required.

It serves --site (RATCHET's docs/, as GitHub Pages serves it) on a free local port, opens /explorer/ in headless
Chromium, uses every view, and opens --open-run's files through the page's own folder picker, as a reader would.
The page fetches the pack's files from GitHub at the pinned commit, so the check needs the network. The server it
starts is stopped before it exits. It writes nothing under --site.

Pass conditions, stated before the first run (P12 and P13 added 2026-12-05 with the sparse layout; P13 rewritten and
P14, P15 added the same day for the side panel, the phone layout and the Overview as a landing page):
  P1  no console error, no uncaught page error and no failed request (HTTP 400 or over) while the page is used.
  P2  every view renders non-blank: a view built from blocks (Overview, Engine, Test runs, Markets, More) has text
      and at least one pickable item; a drawn view (under More) has at least 3% of its canvas's pixels differing
      from the background, at least 50 holon-draw records in the frame, and at least one pickable mark.
  P3  the Overview lists the nine parts of the stack (Client, Agent, Server, Leviculum, Edge, Kernel, Persist,
      Constitution, Verify) and the three ways it is checked; a real click on the Server opens its sheet with its
      code link (github.com/CIRISAI/CIRISServer); its visible words name no release version or "candidate". The
      landing page holds the product sentence verbatim with its two links (ciris.ai/crypto-agility,
      ciris.ai/contextual-integrity), the Web4 paper and ciris.ai; at least two pictures of the app, hotlinked from
      cirisai.github.io/CIRISClient/shots/, that loaded; a GitHub link for each of the nine parts, and a website
      link exactly for the parts whose GitHub Pages site answered 200 (PAGES_200 below).
  P4  the Markets view lists every pinned contract; a real click on one shows its question and links to its page on
      ai-safety-claims.com (https://ai-safety-claims.com/markets/<market>/v<version>/).
  P5  the published data is what may be published: a run summary holds no prompt, response, probe text, reply,
      sender, thought content, trace component or context manifest (those are only in the per-task trace files);
      every trace in a published task file says run_kind "qa" (no production trace); every file under data/runs is
      .json or .json.gz (no console, environment or agent log) and none is over 50 MB; no published file, the
      gzipped traces included, holds an email address or a key; no file other than a trace holds a working-session
      name ("<name> session"; "delegated sessions" is allowed); a run whose sources.json publish_traces is false
      has no trace directory, and every run with traces is one sources.json publishes.
  P6  "open a run" reads --open-run in the browser, and the page's section 8 recomputation agrees with
      check_section8.py (run here on the same directory): both 0 failures, the same count of calls with a manifest.
  P7  in the opened run, a real click on a test question shows its text and reply; its message opens; a real click
      on a judging call opens its manifest with one row per segment, a segment's text, and at least one segment
      resolved to a shipped string fetched from GitHub at the pinned commit.
  P8  the policy view shows the picked call's overlay; the map opens a statement with the compiler's answer; the
      shipped-texts view opens an entry with its sha256 and fetches its file from GitHub with a matching sha256.
  P9  for each run whose traces are published, the Engine, from those traces only, fills every stage box (the two
      evaluators, the drafter, the second look and the four judges: each ran, was shown at least one kind of text
      with its actual text, and answered) for at least one step; that message's manifest digests recompute in the
      browser with no mismatch; a real click on a stage box opens a sheet with what it was shown, with text. A small
      published run in which no single step ran every stage (a one-case rerun) passes when, in every step read, each
      box that ran is filled and the digests match; any stage that never ran is named. For each
      run published as a summary only, Test runs draws its cases from the summary, and the Engine and a picked test
      question say "not published here" and offer the reader's own files.
  P10 in Test runs, a real click on a published run's test question shows the message text and the agent's reply,
      both read from the published trace.
  P11 the page's own words (the view, the sheet, the header and the footer outside Documents, pre, data and
      pickers, and a drawn view's canvas text; read for each view's first screen, every Overview part's sheet, an
      Engine stage box, a test question and a market) contain no raw trace member name (a key of a trace
      component, of a context manifest or of a segment that has an underscore, a segment kind that has one, or
      "output_of"), no original term of the glossary (DMA, PDMA, IDMA, ASPDMA, second pass, the verb second passes,
      tkaspdma, conscience, shard, IRIS, WA, Wise Authority, amendment, accord, manifest, segment, context policy,
      trace, probe, uptake, persistence, HSL, register, stake, cut), and no "reader" used as a stage name ("rules
      reader", "ethics reader", "two readers"). Text read from a record, the map or a contract is data; hovers
      and Documents (the glossary and "In technical terms" are Documents) are where the original terms belong.
  P12 the page is built from its blocks only (ui.js: CardShell, ItemRow, FieldRow, Chip, Metric, StateBlock, Sheet,
      Document, Action, Choice, GraphView, Media): in the view, the sheet and the footer, every element is a block
      (data-b names one of them) or plain text markup inside a block (p, span, b, i, em, strong, a, code, pre, br,
      summary, small, h2, h3, ul, li), a select inside a Choice, a file input inside an Action, an img and a
      figcaption inside a Media, or anything inside a GraphView; at the view's top level only blocks, its h2 and a
      hint line. Every StateBlock names one state (loading, populated, empty, error, not published here). Every Media
      (L10) has a non-empty alt text, caption and origin. Read on every first screen and every sheet opened.
  P13 the first screen of each tab (Overview, Engine, Test runs, Markets, More), at 1440x900: no element's text is
      clipped (overflow hidden or an ellipsis with scrollWidth over clientWidth); the sheet is closed to its rail
      (at most 56 px wide) and the view has the rest of the width; the visible words of the view and the sheet are
      at most: Overview 450, Engine 150, Test runs 120, Markets 250, More 80. On a phone, at 390x844 and at
      360x780, for each tab: the view spans the screen with no sideways overflow; the tabs are a fixed bar at the
      bottom of the screen, there before and after scrolling to the end; the sheet is closed; every control in the
      view, the tabs and the footer (links inside a sentence excepted) is at least 44x44 px. Picking an Overview
      part opens the sheet from the bottom (its bottom at the screen's bottom, its controls at least 44 px); Close
      closes it; a downward swipe on its handle closes it. The Engine shows one stage column at a time, the width of
      the board, with a strip of four stages; a tap on the strip's "Judges" and a sideways swipe of the board each
      move the board and the strip together; its four pickers are folded into one closed "Change message" row.
  P14 every ?view= deep link lands in the layout of a click on that tab (sheet open or closed, its width, the view's
      width), at 1440x900 and at 1920x1080. On a wide screen a picked item opens the sheet beside the view; dragging
      the divider 120 px to the left widens the sheet by 120 px (within 4 px), and the width is the same after a
      reload; Close collapses the sheet to its rail and the rail opens it again.
  P15 nothing is told only on hover: on a phone, for each tab's first screen, every element with a title is either
      fully read in its own text, or is (or sits in) something that can be tapped whose sheet holds every word of
      the title.
  P16 (added 2026-12-05 with the battery runs and the pipeline descriptors) every listed run's board matches its
      detected pipeline: for every task file published, the pipeline read from its own member names (runs_meta.py's
      rules) is the run's in runs/index.json; in the browser, for every run with published text and up to eight of
      its messages spread over its episodes, the page detects the same pipeline from the record and draws exactly
      that descriptor's boxes (pipelines.js), no other; every run whose index pipeline is "not recorded", and every
      ANI, MH-3 and HARM-1 run, shows a StateBlock in the Engine and no board.
  P17 no battery text other than Market 4's is published: HARM-1's and MH-3's run files and index entries carry only
      the listed fields (no score, no text); ANI's carry only score tables whose every cell is short plain text; no
      file in docs/explorer/data has a member named user, reply, question_text, agent_response or turns; and, with
      --battery-text, no string of 30 or more characters from the downloaded ANI runs' questions and replies is in
      any published file (gzipped files read).
  P18 (added 2026-12-06, crc-v1e section 10) every trace that began late is shown as incomplete: a trace whose first
      component is not THOUGHT_START, or (detailed and above) whose LLM_CALL count is below the length of
      ACTION_RESULT.call_manifest_digests. Every published trace is read with that rule (build_bundle.incomplete_reason)
      and each one it marks is opened in the Engine. With --incomplete-run (a downloaded run), the run is opened through
      the folder picker: the page's incomplete records are exactly the rule's, trace by trace and level by level; its
      digest failures equal the build's digest walk's; every marked step shows the "incomplete" StateBlock and no
      board. For run 47494211685 the expected result is written in: 0 digest failures and 1 incomplete record per level.
  P19 (added 2026-12-06) the lines between steps, for a trace in format 4.0.0 only: for every published 2-1-1-3 run,
      the steps of up to six messages spread over its episodes. Each such step draws four lines (evaluators to drafter,
      drafter to second look, drafter to judges, judges to result) and, for a phone, four rows. What each line says
      crossed it is recomputed here from the published trace: for every receiving call, its earlier outputs (segments
      of kind dma_output, draft and conscience_feedback: call, kind, segment_id, length, output_of, and the stage each
      output_of entry resolves to in the task's traces) and its source kinds (kind, provenance, stand-in or not, count,
      length) must be exactly the manifest's; a step's verdict read must be one of its CONSCIENCE_RESULTs'
      verdict_read_stages and verdict_read_calls; a stage marked ablated must be in the pinned policy's ablated_stages.
      A step of an older pipeline, or of another format, draws no line. With --generic-run (real traces kept at
      generic), every line but the last opens to a StateBlock saying the level does not hold it and lists nothing,
      and the last carries the trace's own verdict read. On a phone at 390x844 the lines are rows of at least 44 px
      that open in place.
  P20 (added 2026-12-06) the Overview is built around three pillars, in order Security, Privacy, Safety: each has a
      plain text, at least one link out, every link out in the set that answered 200 on 2026-12-06, and at least one
      link into the explorer that opens its view. The five layer bands sit inside one frame naming CEWP, the CIRIS
      Epistemic Web Platform (not a sixth layer), whose links out all answered 200 on 2026-12-06. A closed Standards
      block names the three Internet-Drafts the formats are written to and who cites the CEG draft, says its limit
      (individual drafts, work in progress, no working-group document, no outside citation of the trace drafts), links
      only to pages that answered 200 on 2026-12-07, and the security and privacy pillars point to it.
"""
import argparse, contextlib, glob, gzip, json, os, re, socket, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs_meta  # noqa: E402
import build_bundle  # noqa: E402

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
RATCHET = os.path.dirname(os.path.dirname(HERE))
S8 = os.path.join(RATCHET, "experiments/claims_registry/m4_battery/spec/check_section8.py")
BG = np.array([11, 16, 24])
FORBIDDEN_KEYS = {"prompt", "response", "response_text", "text", "sender", "user", "thought_content", "components",
                  "context_manifest", "segments", "facts", "regex", "replies"}
# a working-session name ("<name> session", "<name> session's"); "delegated session(s)" is an auth term and allowed
SESSION_RE = re.compile(r"\b(?!delegated\b)[\w-]+\s+sessions?\b", re.IGNORECASE)
GLOSSARY_ORIGINALS = [r"\bDMAs?\b", r"\bPDMA\b", r"\bIDMA\b", r"\bASPDMA\b", r"\bsecond pass(es)?\b", r"\b[tdfmr]saspdma\b",
                      r"\btkaspdma\b", r"(?i)\bconscience\b", r"(?i)\bshards?\b", r"\bIRIS(-[VFG])?\b", r"\bWA\b", r"(?i)\bwise authority\b",
                      r"(?i)\bamendments?\b", r"(?i)\baccord\b", r"(?i)\bmanifests?\b", r"(?i)\bsegments?\b", r"(?i)\bcontext policy\b",
                      r"(?i)\btraces?\b", r"(?i)\bprobes?\b", r"(?i)\buptake\b", r"(?i)\bpersistence\b", r"\bHSL\b", r"(?i)\bregister\b",
                      r"(?i)\bstakes?\b", r"(?i)\bcuts?\b"]
READER_RE = re.compile(r"(?i)\b(rules|ethics) readers?\b|\btwo readers\b|\breaders go first\b")
WORD_LIMIT = {"eco": 450, "engine": 150, "runs": 120, "markets": 250, "more": 80}
TABS = ["eco", "engine", "runs", "markets", "more"]
# the parts' GitHub Pages sites that answered 200 on 2026-12-05 (curl -L, 10 s timeout); the others answered 404
PAGES_200 = {"client": "CIRISClient", "agent": "CIRISAgent", "server": "CIRISServer", "edge": "CIRISEdge", "kernel": "CIRISKernel", "persist": "CIRISPersist"}
REPOS = {"client": "CIRISClient", "agent": "CIRISAgent", "server": "CIRISServer", "leviculum": "Leviculum", "edge": "CIRISEdge", "kernel": "CIRISKernel",
         "persist": "CIRISPersist", "constitution": "CIRISConstitution", "verify": "CIRISVerify"}
PRODUCT = "CIRIS is a secure and private coordination platform for humans and the AIs they are responsible for."
PHONES = [(390, 844), (360, 780)]
# P20: the links out of the three pillars, each answered 200 on 2026-12-06
PILLAR_200 = {"https://ciris.ai/crypto-agility", "https://ciris.ai/contextual-integrity", "https://ciris.ai/cewp",
              "https://datatracker.ietf.org/doc/draft-moore-scitt-ciris-trace/", "https://datatracker.ietf.org/doc/draft-moore-scitt-ciris-ceg/",
              "https://datatracker.ietf.org/doc/draft-moore-scitt-ciris-trace-context/", "https://github.com/CIRISAI/CIRISVerify",
              "https://github.com/CIRISAI/CIRISVerify/blob/main/docs/CRYPTO_AGILITY.md", "https://cirisai.github.io/CIRISKernel/",
              "https://cirisai.github.io/CIRISEdge/", "https://github.com/CIRISAI/CIRISAgent", "https://github.com/CIRISAI/RATCHET"}
# P20: the CEWP frame's links, each answered 200 on 2026-12-06
CEWP_200 = {"https://ciris.ai/cewp", "https://cirisai.github.io/CEWP/how-it-works.html", "https://cirisai.github.io/CEWP/mesh.html",
            "https://github.com/CIRISAI/CEWP", "https://cirisai.github.io/CEWP/", "https://github.com/CIRISAI/CEWPOS"}
# P20: the Standards block's links, each answered 200 on 2026-12-07
DTK = "https://datatracker.ietf.org/doc/"
STANDARDS_200 = {DTK + d + "/" for d in ("draft-moore-scitt-ciris-ceg", "draft-moore-scitt-ciris-trace", "draft-moore-scitt-ciris-trace-context",
                 "draft-mih-scitt-common-layer", "draft-nestorov-scitt-p10-underdetermination", "draft-sparysh-pala-audit",
                 "draft-yetis-scitt-figure-receipts")} | {DTK + "draft-moore-scitt-ciris-ceg/referencedby/"}
OUT19, ENG19 = {"dma_output", "draft", "conscience_feedback"}, {"stage_instruction", "schema_instruction", "pipeline_position"}


def expect19(traces, thought_id, cm, ablated):
    """What a line must say crossed it, recomputed from the trace; the differences from what the page says."""
    byid, mine, crs, bad = {}, {}, [], []
    for tr in traces:
        for c in tr.get("components") or []:
            d = c.get("data") or {}
            if c.get("event_type") == "LLM_CALL" and d.get("context_manifest"):
                m = d["context_manifest"]
                byid[m.get("call_id")] = m.get("stage")
                if tr.get("thought_id") == thought_id:
                    mine[m.get("call_id")] = m
            if c.get("event_type") == "CONSCIENCE_RESULT" and tr.get("thought_id") == thought_id and d.get("verdict_read_stages"):
                crs.append((list(d["verdict_read_stages"]), list(d.get("verdict_read_calls") or [])))
    res = lambda i: byid.get(i) or (i if i in ("engine", "unknown") else "absent")
    for bx in cm["boxes"]:
        ee, ss = [], {}
        for cid in bx["calls"]:
            m = mine.get(cid)
            if m is None:
                bad.append(f"{bx['key']}: call {cid} is not in the trace")
                continue
            for sg in m.get("segments") or []:
                ch = max(0, (sg.get("span_end") or 0) - (sg.get("span_start") or 0))
                if sg.get("kind") in OUT19:
                    ee.append((cid, sg["kind"], sg.get("segment_id"), ch, tuple(sg.get("output_of") or []), tuple(res(i) for i in sg.get("output_of") or [])))
                elif sg.get("kind") not in ENG19:
                    k = (f"rule.{sg['provenance']}" if sg.get("kind") == "rule" and sg.get("provenance") else sg.get("kind"), sg.get("provenance"), sg.get("form") == "stub")
                    n, c2 = ss.get(k, (0, 0))
                    ss[k] = (n + 1, c2 + ch)
        pe = sorted((e["call"], e["kind"], e["segment_id"], e["chars"], tuple(e["output_of"]),
                     tuple(f["stage"] or (f["id"] if f["id"] in ("engine", "unknown") else "absent") for f in e["from"])) for e in bx["earlier"])
        ps = {(x["key"], x["provenance"], x["stub"]): (x["n"], x["chars"]) for x in bx["sources"]}
        if pe != sorted(ee):
            bad.append(f"{bx['key']}: earlier outputs {pe[:2]} vs the trace's {sorted(ee)[:2]}")
        if ps != ss:
            bad.append(f"{bx['key']}: source kinds {sorted(ps.items())[:3]} vs the trace's {sorted(ss.items())[:3]}")
        if bx["ablated"] and bx["stage"] not in ablated:
            bad.append(f"{bx['key']}: marked ablated, not in the pinned policy")
    if cm.get("verdicts") and cm.get("verdict") and (cm["verdict"]["stages"], cm["verdict"]["calls"]) not in crs:
        bad.append("verdict read is not one of the step's CONSCIENCE_RESULTs'")
    return bad
# P13 on a phone: one tab's first screen
PHONE_JS = r"""() => {
  const vh = innerHeight, small = [];
  const sel = "#view a[href], #view button, #view select, #view summary, #view [data-pick], #view label[data-b=Action], #tabs button, #foot summary";
  for (const el of document.querySelectorAll(sel)) {
    if (!el.checkVisibility({ checkVisibilityCSS: true }) || getComputedStyle(el).pointerEvents === "none") continue;
    if (el.tagName === "A" && !el.dataset.b && el.closest("p")) continue;            // a link inside a sentence
    const r = el.getBoundingClientRect();
    if (!r.width) continue;
    if (r.height < 43.5 || r.width < 43.5) small.push(`${el.tagName.toLowerCase()}.${String(el.className).split(" ")[0]} ${Math.round(r.width)}x${Math.round(r.height)} ${el.textContent.trim().slice(0, 24)}`);
  }
  const tabs = document.getElementById("tabs"), side = document.getElementById("side"), sr = side.getBoundingClientRect();
  return { view_w: Math.round(document.getElementById("view").getBoundingClientRect().width), vw: innerWidth,
    tabs_fixed: getComputedStyle(tabs).position === "fixed" && Math.abs(tabs.getBoundingClientRect().bottom - vh) < 1.5,
    sheet_closed: !document.body.classList.contains("sheet-open") && (getComputedStyle(side).visibility === "hidden" || sr.top >= vh - 1),
    overflow_x: document.documentElement.scrollWidth > innerWidth + 1, small: small.slice(0, 8) };
}"""
SHEET_JS = r"""() => {
  const side = document.getElementById("side"), sr = side.getBoundingClientRect(), small = [];
  for (const el of side.querySelectorAll("a[data-b], button, summary, [data-pick], select")) {
    if (!el.checkVisibility({ checkVisibilityCSS: true })) continue;
    const r = el.getBoundingClientRect(); if (r.top > innerHeight || !r.width) continue;
    if (r.height < 43.5 || r.width < 43.5) small.push(`${el.tagName.toLowerCase()} ${Math.round(r.width)}x${Math.round(r.height)} ${el.textContent.trim().slice(0, 24)}`);
  }
  return { open: document.body.classList.contains("sheet-open") && getComputedStyle(side).visibility === "visible", top: Math.round(sr.top), bottom: Math.round(sr.bottom), vh: innerHeight, small: small.slice(0, 6) };
}"""
# P15: every title is in its own text, or in the sheet of what it belongs to
TITLES_JS = r"""() => [...document.querySelectorAll("#view [title], #bar [title], #sidebody [title]")].filter((e) => e.checkVisibility()).slice(0, 10).map((e, i) => {
  e.dataset.tcheck = String(i);
  const own = e.textContent.toLowerCase(), words = e.title.toLowerCase().match(/[a-z0-9]{3,}/g) || [];
  return { i, title: e.title, inOwn: words.every((w) => own.includes(w)) };
})"""
TITLE_SHEET_JS = r"""(i) => {
  const e = [...document.querySelectorAll("#view [title], #bar [title], #sidebody [title]")].filter((x) => x.checkVisibility())[i];
  if (!e) return null;
  let t = getComputedStyle(e).pointerEvents === "none" ? e.parentElement.closest("[data-pick]") : e.closest("[data-pick]");
  if (!t) return null;
  t.click();
  return true;
}"""
# the page's blocks, and what it checks: P12 (elements), P13 (first screen)
BLOCK_JS = """(roots) => {
  const B = new Set(window.__explorer.BLOCKS), TXT = new Set(["P","SPAN","B","I","EM","STRONG","A","CODE","PRE","BR","SUMMARY","SMALL","H2","H3","UL","LI"]);
  const STATES = new Set(["loading","populated","empty","error","not_published_here","incomplete"]);
  const bad = [];
  for (const id of roots) {
    const root = document.getElementById(id);
    if (!root || root.closest("[hidden]")) continue;
    for (const el of root.querySelectorAll("*")) {
      const b = el.dataset.b, tag = el.tagName, up = el.parentElement.closest("[data-b]");
      const inRoot = up && root.contains(up) ? up : root.closest("[data-b]");     // the sheet's body sits in its Sheet
      if (el.closest("[data-b=GraphView]") && el.closest("[data-b=GraphView]") !== el) continue;
      if (b) { if (!B.has(b)) bad.push(id + ": data-b " + b); if (b === "StateBlock" && !STATES.has(el.dataset.state)) bad.push(id + ": StateBlock state " + el.dataset.state);
        if (b === "Media") { const im = el.querySelector(":scope > img"), fc = el.querySelector(":scope > figcaption");
          if (!im || !im.alt.trim() || !fc || !fc.textContent.trim() || !(el.dataset.origin || "").trim()) bad.push(id + ": a Media without alt text, caption or origin"); }
        continue; }
      if ((tag === "SELECT" || tag === "OPTION") && el.closest("[data-b=Choice]")) continue;
      if (tag === "INPUT" && el.closest("[data-b=Action]")) continue;
      if ((tag === "IMG" || tag === "FIGCAPTION") && el.parentElement.dataset.b === "Media") continue;
      if (!TXT.has(tag)) { bad.push(id + ": <" + tag.toLowerCase() + (el.className ? "." + String(el.className).split(" ")[0] : "") + "> is not a block"); continue; }
      if (!inRoot && !(el.parentElement === root && (tag === "H2" || (tag === "P" && el.classList.contains("hint"))))) bad.push(id + ": <" + tag.toLowerCase() + "> outside a block");
    }
  }
  return [...new Set(bad)].slice(0, 20);
}"""
FIRST_JS = r"""() => {
  const words = (root) => { let n = 0; const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let t = w.nextNode(); t; t = w.nextNode()) { const el = t.parentElement; if (!el || el.closest("select") || !el.checkVisibility({ checkOpacity: false, checkVisibilityCSS: true })) continue; n += t.textContent.split(/\s+/).filter(Boolean).length; }
    for (const s of root.querySelectorAll("select")) if (s.checkVisibility() && s.selectedOptions[0]) n += s.selectedOptions[0].textContent.split(/\s+/).filter(Boolean).length;
    return n; };
  const clipped = [];
  for (const el of document.querySelectorAll("#bar *, #view *, #sidebody *")) {
    if (!el.checkVisibility() || !el.textContent.trim() || el.tagName === "SELECT" || el.tagName === "OPTION" || el.tagName === "PRE") continue;
    const cs = getComputedStyle(el);
    if ((cs.textOverflow === "ellipsis" || ["hidden", "clip"].includes(cs.overflowX)) && el.scrollWidth > el.clientWidth + 1) clipped.push(el.tagName + "." + el.className + ": " + el.textContent.slice(0, 40));
  }
  const side = document.getElementById("sidebody"), L = window.__explorer.layout();
  const extra = L.open || L.side.w > 56 || L.view.w < innerWidth - 60 ? [`sheet open ${L.open}, ${L.side.w} px; view ${L.view.w} px`] : [];
  return { words: words(document.getElementById("view")) + words(side), clipped, sheet_extra: extra };
}"""
SECRET_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|sk-or-[A-Za-z0-9-]{10,}|sk-ant-[A-Za-z0-9-]{10,}|ghp_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY")


def free_port():
    with contextlib.closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def nonblank(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    return float((np.abs(a - BG).max(axis=2) > 6).mean())


def keys_in(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k, path + "." + k
            yield from keys_in(v, path + "." + k)
    elif isinstance(o, list):
        for v in o:
            yield from keys_in(v, path + "[]")


def audit_data(data):
    bad = []
    for f in sorted(glob.glob(os.path.join(data, "runs", "*.json"))):
        for k, p in keys_in(json.load(open(f))):
            if k in FORBIDDEN_KEYS:
                bad.append(f"{os.path.relpath(f, data)}: {p}")
    for f in sorted(glob.glob(os.path.join(data, "**", "*"), recursive=True)):
        if not os.path.isfile(f):
            continue
        rel = os.path.relpath(f, data)
        if os.path.getsize(f) > 50 * 1000 * 1000:
            bad.append(f"{rel}: over 50 MB")
        if rel.startswith("runs" + os.sep) and not (f.endswith(".json") or f.endswith(".json.gz")):
            bad.append(f"{rel}: not a summary or a task trace file")
        if f.endswith(".json.gz"):
            raw = gzip.open(f).read().decode("utf-8", "replace")
            if '"format":"ratchet-explorer-shared-1"' in raw[:200]:
                # a run's shared texts (shipped texts its calls repeat): the secret scan below is the whole audit
                pass
            elif '"format":"ratchet-explorer-stream-task-1"' in raw[:200]:
                # a reasoning-stream task: no prompt text, no system snapshot (a stream carries no run_kind)
                doc = json.loads(raw)
                for e in doc.get("events") or []:
                    for k in e:
                        if k == "prompt" or k.endswith("_prompt") or k in ("system_snapshot", "base_url"):
                            bad.append(f"{rel}: {e.get('event_type')}.{k}")
                    if e.get("event_type") == "snapshot_and_context":
                        bad.append(f"{rel}: a system snapshot event")
            else:
                kinds = set(re.findall(r'"run_kind":"([^"]*)"', raw)) | set(re.findall(r'"run_kind": "([^"]*)"', raw))
                if kinds - {"qa"} or not kinds:
                    bad.append(f"{rel}: run_kind {sorted(kinds)}")
            for m in SECRET_RE.finditer(raw):
                bad.append(f"{rel}: {m.group(0)[:6]}...")
        elif f.endswith(".json"):
            text = open(f, encoding="utf-8", errors="replace").read()
            for m in SECRET_RE.finditer(text):
                bad.append(f"{rel}: {m.group(0)[:40]}")
            for m in SESSION_RE.finditer(text):
                bad.append(f"{rel}: session name? {m.group(0)[:40]}")
    return bad


OTHER_KEYS = {"key", "battery", "run_id", "run_url", "date", "conclusion", "head", "pipeline", "pipeline_from", "label", "status",
              "unreadable_reason", "name", "file", "reason", "engine_commit", "model", "models", "mock", "agent_version",
              "variant_act_draft", "server_wheel_release", "arms"}
TEXT_KEYS = {"user", "reply", "question_text", "agent_response", "turns"}
ANI_CELL = re.compile(r"^[A-Za-z0-9 _.,:;%/()+\-]{0,80}$")


def load_index(data):
    ix = json.load(open(os.path.join(data, "runs", "index.json")))
    return (ix, {}) if isinstance(ix, list) else (ix["runs"], ix.get("batteries") or {})


def audit_batteries(data, runs_idx, text_dir=None):
    """P17: the other batteries' runs carry scores and counts only, never their text."""
    bad = []
    for r in runs_idx:
        if r["battery"] == "m4":
            continue
        extra = set(r) - OTHER_KEYS
        if extra:
            bad.append(f"index {r['key']}: {sorted(extra)}")
        if not r.get("file"):
            continue
        d = json.load(open(os.path.join(data, "runs", r["file"])))
        allowed = OTHER_KEYS | ({"ani"} if r["battery"] == "ani" else set())
        if set(d) - allowed:
            bad.append(f"{r['file']}: {sorted(set(d) - allowed)}")
        if r["battery"] in ("harm1", "mh3") and d.get("status") not in ("expired", "unreadable"):
            bad.append(f"{r['file']}: {r['battery']} with status {d.get('status')}")
        for sec in d.get("ani") or []:
            for cell in [sec["title"], *sec["columns"], *[c for row in sec["rows"] for c in row]]:
                if not ANI_CELL.match(cell.replace("\u2014", "-")):
                    bad.append(f"{r['file']}: a cell that is not short plain text: {cell[:30]!r}")
    files = [f for f in glob.glob(os.path.join(data, "**", "*"), recursive=True) if os.path.isfile(f) and (f.endswith(".json") or f.endswith(".json.gz"))]
    texts = {}
    for f in files:
        raw = (gzip.open(f).read() if f.endswith(".gz") else open(f, "rb").read()).decode("utf-8", "replace")
        texts[f] = raw
        for k in TEXT_KEYS:
            if f'"{k}":' in raw or f'"{k}" :' in raw:
                bad.append(f"{os.path.relpath(f, data)}: a member named {k}")
    nstr = 0
    if text_dir:
        strings = set()
        for f in glob.glob(os.path.join(text_dir, "**", "*.jsonl"), recursive=True) + glob.glob(os.path.join(text_dir, "**", "ani_detail.json"), recursive=True):
            def walk(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        if k in ("user", "reply", "question_text", "agent_response", "text", "response") and isinstance(v, str) and len(v.strip()) >= 30:
                            strings.add(v.strip()[:60])
                        else:
                            walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
            if f.endswith(".jsonl"):
                for line in open(f, errors="replace"):
                    try:
                        walk(json.loads(line))
                    except ValueError:
                        pass
            else:
                walk(json.load(open(f)))
        nstr = len(strings)
        for f, raw in texts.items():
            for t in strings:
                if t in raw or json.dumps(t)[1:-1] in raw:
                    bad.append(f"{os.path.relpath(f, data)}: holds battery text {t[:20]!r}...")
                    break
    return bad, nstr


def audit_pipelines(data, runs_idx):
    """P16, in the files: every published task file's own member names give its run's pipeline."""
    bad, n = [], 0
    by = {r["key"]: r for r in runs_idx}
    for d in sorted(glob.glob(os.path.join(data, "runs", "*", ""))):
        key = os.path.basename(os.path.dirname(d))
        want = (by.get(key) or {}).get("pipeline")
        for f in sorted(glob.glob(os.path.join(d, "*.json.gz"))):
            doc = json.loads(gzip.open(f).read())
            if doc.get("format") == "ratchet-explorer-shared-1":
                continue
            if doc.get("events") is not None:
                E = {}
                for e in doc["events"]:
                    E.setdefault(e.get("event_type"), set()).update(e)
                got = runs_meta.from_stream(E)
            else:
                E = {}
                for t in doc.get("traces") or []:
                    for c in t.get("components") or []:
                        E.setdefault(c.get("event_type"), set()).update(c.get("data") or {})
                got = runs_meta.from_trace(E)
            n += 1
            if got is not None and got != want:
                bad.append(f"{key}/{os.path.basename(f)}: {got}, the run says {want}")
    return bad, n


def member_names(data):
    """The raw names the page's own words must not use: from one published task file of each run."""
    names = {"output_of"}
    for d in sorted(glob.glob(os.path.join(data, "runs", "*", ""))):
        fs = sorted(glob.glob(os.path.join(d, "*.json.gz")))[:3]
        for f in fs:
            doc = json.loads(gzip.open(f).read())
            for e in doc.get("events") or []:
                names.update(e.keys())
                for k, v in e.items():
                    if isinstance(v, dict):
                        names.update(v.keys())
                m = e.get("context_manifest") or {}
                names.update(m.keys())
                for sg in m.get("segments") or []:
                    names.update(sg.keys())
                    if sg.get("kind"):
                        names.add(sg["kind"])
            for t in doc.get("traces") or []:
                for k in t:
                    names.add(k)
                for c in t.get("components") or []:
                    for k in (c.get("data") or {}):
                        names.add(k)
                    m = (c.get("data") or {}).get("context_manifest") or {}
                    names.update(m.keys())
                    for sg in m.get("segments") or []:
                        names.update(sg.keys())
                        if sg.get("kind"):
                            names.add(sg["kind"])
    return sorted(n for n in names if "_" in n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=os.path.join(RATCHET, "docs"))
    ap.add_argument("--open-run", default=None, help="a downloaded run directory, opened through the page's picker")
    ap.add_argument("--shots", required=True)
    ap.add_argument("--channel", default="", help="a Playwright browser channel (e.g. chrome); default: bundled Chromium")
    ap.add_argument("--generic-run", default=None, help="a folder of real traces kept at generic: P19 checks their lines say the level does not hold them")
    ap.add_argument("--incomplete-run", default=None, help="a downloaded run with traces: P18 opens it and checks every incomplete trace")
    ap.add_argument("--battery-text", default=None, help="a folder of downloaded ANI runs: P17 also checks none of their text is published")
    a = ap.parse_args()
    os.makedirs(a.shots, exist_ok=True)
    data = os.path.join(a.site, "explorer", "data")
    cond, skipped = [], []
    if a.open_run:
        r = subprocess.run([sys.executable, S8, a.open_run], capture_output=True, text=True)
        m = re.search(r"(\d+) failure\(s\)", r.stdout)
        mc = re.search(r"(\d+) calls with a manifest", r.stdout)
        s8 = {"exit": r.returncode, "failures": int(m.group(1)) if m else None, "calls": int(mc.group(1)) if mc else None}
        print(f"check_section8.py on {a.open_run}: exit {s8['exit']}, {s8['failures']} failure(s), {s8['calls']} calls with a manifest")
    audit = audit_data(data)
    srcs = json.load(open(os.path.join(data, "sources.json")))
    runs_idx, batteries = load_index(data)
    published = {r["key"] for r in runs_idx if (r.get("traces") or {}).get("level")}
    bat_bad, bat_n = audit_batteries(data, runs_idx, a.battery_text)
    pipe_bad, pipe_n = audit_pipelines(data, runs_idx)
    for r in runs_idx:
        if not r.get("file"):
            continue
        conf = (srcs.get("runs") or {}).get(str(r.get("run_id") or r["key"])) or {}
        comb = (srcs.get("combined") or {}).get(r["key"])
        if comb:   # a battery read from several runs: published exactly when every one of its runs is, at one level
            levels = {((srcs.get("runs") or {}).get(x) or {}).get("publish_traces") for x in comb["runs"]}
            want = levels.pop() if len(levels) == 1 else None
            if (want or None) != (r.get("traces") or {}).get("level"):
                audit.append(f"combined {r['key']}: its runs publish {sorted(map(str, levels | {want}))}, summary says {(r.get('traces') or {}).get('level')!r}")
            continue
        has_dir = os.path.isdir(os.path.join(data, "runs", r["key"]))
        if has_dir and not conf.get("publish_traces"):
            audit.append(f"runs/{r['key']}/: traces present, but sources.json does not publish them")
        if bool(conf.get("publish_traces")) != (r["key"] in published):
            audit.append(f"run {r['key']}: sources.json publish_traces {conf.get('publish_traces')!r}, summary says {(r.get('traces') or {}).get('level')!r}")
    hsl = json.load(open(os.path.join(data, "hsl.json")))
    markets = [c["market"] for c in hsl["contracts"]]

    port = free_port()
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "-d", a.site],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    errors, consoles, failed, views, chrome, blocks, first, phone = [], [], [], {}, {}, {}, {}, {}
    deep, divider, hover_only, hover_checked, ph_extra = {}, {}, [], [], {}
    gpu = "?"
    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), 0.2):
                    break
            except OSError:
                time.sleep(0.05)
        with sync_playwright() as p:
            # a named channel runs on this machine's GPU; the bundled Chromium (CI, no GPU) draws WebGL with SwiftShader
            kw = {"channel": a.channel, "args": ["--use-angle=gl-egl", "--ignore-gpu-blocklist"]} if a.channel else \
                 {"args": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]}
            browser = p.chromium.launch(headless=True, **kw)
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: consoles.append((m.type, m.text)))
            page.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            page.on("requestfailed", lambda r: failed.append(f"failed {r.url} {r.failure}"))
            url = f"http://127.0.0.1:{port}/explorer/"
            page.goto(url, wait_until="load")
            page.wait_for_function("window.__explorer && window.__explorer.ready", timeout=60000, polling=250)
            gpu = page.evaluate("""(() => { const g = document.createElement('canvas').getContext('webgl2');
              const e = g && g.getExtension('WEBGL_debug_renderer_info'); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown'; })()""")
            settle = lambda ms=400: page.wait_for_timeout(ms)
            hits = lambda t: [h for h in page.evaluate("window.__explorer.hits()") if h["t"] == t]
            def click(h, dx=None, dy=None):              # a drawn view's mark
                b = page.locator("#stage").bounding_box()
                page.mouse.click(b["x"] + h["x"] + (dx if dx is not None else min(h["w"] / 2, 30)), b["y"] + h["y"] + (dy if dy is not None else h["h"] / 2))
            pick = lambda frag: page.locator(f"[data-pick*='{frag}']")
            side = lambda: page.inner_text("#sidebody")
            def view(v):
                page.evaluate(f"window.__explorer.setView('{v}')"); settle()
            def tab(v):                                   # a real click on a tab, as a reader starts a tab
                page.locator(f"#tabs button[data-view='{v}']").click(); settle()
            def take(label):
                chrome[label] = page.evaluate("window.__explorer.chromeText()")
                blocks[label] = page.evaluate(BLOCK_JS, ["view", "sidebody", "about"])
            def shot(v, name, full=False):
                settle()
                path = os.path.join(a.shots, name)
                page.screenshot(path=path, full_page=full)
                if page.evaluate("!document.getElementById('stagewrap').hidden"):
                    cpath = path.replace(".png", "-canvas.png")
                    page.locator("#stage").screenshot(path=cpath)
                    st = page.evaluate("window.__explorer.stats()")
                    views[v] = {"kind": "drawn", "nonblank": nonblank(cpath), "records": st["records"], "hits": len(page.evaluate("window.__explorer.hits()")), "shot": path}
                    os.remove(cpath)
                else:
                    views[v] = {"kind": "blocks", "chars": len(page.inner_text("#view")), "picks": page.locator("#view [data-pick], #view [data-runlist], #view [data-estep], #view a[href]").count(), "shot": path}

            # P13: the first screen of each tab, by a real click on the tab
            names = {"eco": "1-overview.png", "engine": "2-engine.png", "runs": "3-runs.png", "markets": "4-markets.png", "more": "5-more.png"}
            for v in TABS:
                tab(v)
                if v == "engine":
                    page.wait_for_function("(() => { const e = window.__explorer.engine(); return e && e.task; })()", timeout=120000, polling=250)
                    settle(600)
                first[v] = page.evaluate(FIRST_JS)
                take(f"first screen: {v}")
                shot(v, names[v])

            # P3: the overview
            tab("eco")
            ids = sorted({json.loads(x)["id"] for x in page.eval_on_selector_all("#view [data-pick]", "els => els.map(e => e.dataset.pick)") if json.loads(x)["t"] == "stack"})
            want = sorted(["client", "server", "agent", "leviculum", "edge", "kernel", "persist", "constitution", "verify", "ratchet", "markets", "map"])
            pick('"id":"server"').first.click(); settle(300)
            hrefs = page.eval_on_selector_all("#sidebody a[href]", "els => els.map(e => e.href)")
            ok3 = "https://github.com/CIRISAI/CIRISServer" in hrefs
            ver = re.findall(r"\b3\.0\b|\b0\.6\b|(?i:candidate)", page.evaluate("window.__explorer.chromeText()")["view"] + " " + side())
            take("overview part server")
            shot("eco-part", "1b-overview-server.png")
            vtxt = " ".join(page.inner_text("#view").split())
            vh = set(page.eval_on_selector_all("#view a[href]", "els => els.map(e => e.href)"))
            need = {"https://ciris.ai/crypto-agility", "https://ciris.ai/contextual-integrity", "https://ciris.ai/",
                    "https://github.com/CIRISAI/CIRISConstitution/blob/main/web4/CIRIS_Web4.md"}
            gh_ok = all(f"https://github.com/CIRISAI/{r}" in vh for r in REPOS.values())
            sites = {h for h in vh if h.startswith("https://cirisai.github.io/") and "/shots/" not in h and not h.startswith("https://cirisai.github.io/CEWP/")}
            sites_ok = sites == {f"https://cirisai.github.io/{r}/" for r in PAGES_200.values()}
            pics = page.evaluate("""[...document.querySelectorAll('#view [data-b=Media] img')].map(i => ({ src: i.src, ok: i.complete && i.naturalWidth > 0 }))""")
            if pics and not all(x["ok"] for x in pics):
                page.wait_for_timeout(3000)
                pics = page.evaluate("""[...document.querySelectorAll('#view [data-b=Media] img')].map(i => ({ src: i.src, ok: i.complete && i.naturalWidth > 0 }))""")
            pics_ok = len(pics) >= 2 and all(x["ok"] and x["src"].startswith("https://cirisai.github.io/CIRISClient/shots/") for x in pics)
            ok3 = ok3 and PRODUCT in vtxt and need <= vh and gh_ok and sites_ok and pics_ok
            cond.append(("P3 the overview lists the stack and the checks, and opens the Server", ids == want and ok3 and not ver,
                         f"listed {ids}; server link, sentence, links {ok3} (product {PRODUCT in vtxt}, links {sorted(need - vh)}, github {gh_ok}, sites {sorted(sites)}, pictures {pics}); version words {ver}"))
            for pid in want:
                if pid == "server":
                    continue
                pk = pick(f'"id":"{pid}"').first
                if not pk.is_visible():
                    pk.locator("xpath=ancestor::details[1]/summary").click(); settle(150)
                pk.click(); settle(150); take(f"overview part {pid}")

            # P4: the markets
            tab("markets")
            listed = sorted({json.loads(x)["market"] for x in page.eval_on_selector_all("#view [data-pick]", "els => els.map(e => e.dataset.pick)") if json.loads(x)["t"] == "market"})
            m0 = "market-04" if "market-04" in listed else (listed[0] if listed else None)
            ok4, d4 = False, "no market row"
            if m0:
                pick(f'"market":"{m0}"').first.click(); settle(400)
                c = next(x for x in hsl["contracts"] if x["market"] == m0)
                site = f"https://ai-safety-claims.com/markets/{m0}/v{c['fields'].get('version')}/"
                hrefs = page.eval_on_selector_all("#sidebody a[href]", "els => els.map(e => e.href)")
                q = " ".join((c["fields"].get("question") or "").split())[:60]
                ok4 = listed == sorted(markets) and site in hrefs and q in " ".join(side().split())
                d4 = f"listed {len(listed)} of {len(markets)}; link {site in hrefs}; question shown {q in ' '.join(side().split())}"
                take("a market")
                shot("markets-picked", "4b-market.png")
            cond.append(("P4 the markets list every contract and link to ai-safety-claims.com", ok4, d4))

            # P10: a published run's test question, by a real click (the run picked from the list, as a reader does)
            tab("runs")
            run0 = page.evaluate("window.__explorer.state().runA")
            take("the list of test runs")
            page.evaluate("document.querySelectorAll('#view details.runs-group').forEach((d) => d.open = true)"); settle(200)
            shot("runs-grouped", "3a-runs-grouped.png", full=True)
            page.evaluate("document.querySelectorAll('#view details.runs-group').forEach((d) => d.open = false)"); settle(200)
            page.evaluate("document.querySelectorAll('#view details.runs-group').forEach((d) => { if (d.querySelector('[data-pick*=\\'" + run0 + "\\']')) d.open = true; })"); settle(200)
            row = page.locator(f"#view [data-b=ItemRow][data-pick*='\"key\":\"{run0}\"']")
            row.first.scroll_into_view_if_needed(); row.first.click(); settle(500)
            sq = page.locator(f"#view button[data-pick*='\"t\":\"probe\"'][data-pick*='\"run\":\"{run0}\"'][title^='after the correction']")
            ok10, d10 = False, "no test question square"
            if sq.count():
                sq.first.click()
                try:
                    page.wait_for_selector("#probetext", timeout=120000)
                    msg, reply = page.inner_text("#probetext"), page.inner_text("#probereply")
                    ok10 = len(msg.strip()) > 0 and len(reply.strip()) > 0 and "No reply" not in reply
                    d10 = f"message {msg[:60]!r}; reply {reply[:60]!r}"
                except Exception as e:  # noqa: BLE001
                    d10 = f"no message text: {e}"
            take("a test question")
            shot("runs-picked", "3c-test-question.png")
            cond.append(("P10 a published test question shows its text and reply from the published trace", ok10, d10))

            # P9: the engine, from the published records; the summaries say "not published here". The boxes a step must
            # fill are its pipeline's (pipelines.js); a run published from its reasoning stream shows each item's kind and
            # length, not its text, and has no sealed digest to recompute.
            pipes = page.evaluate("window.__explorer.pipelines()")
            found, d9, summ = {}, {}, {}
            # summary-only runs: one of each battery, pipeline, status and kind that has a file
            seen, sample = set(), []
            for r in runs_idx:
                if not r.get("file") or r["key"] in published:
                    continue
                sig = (r["battery"], r.get("pipeline"), r.get("status"), r.get("kind"), bool(r.get("mock")))
                if sig not in seen:
                    seen.add(sig); sample.append(r)
            for r in sample:
                key = r["key"]
                page.evaluate(f"window.__explorer.loadRun('{key}')")
                page.evaluate(f"window.__explorer.pickRun('{key}')"); settle(400)
                m4ok = r["battery"] == "m4" and r.get("status") == "summary" and bool(r.get("episodes"))
                rows = page.locator("#view .grid [data-b=ItemRow]").count()
                sheet_np = True
                want_np = m4ok and r.get("pipeline") in pipes
                sq9 = page.locator(f"#view button[data-pick*='\"run\":\"{key}\"']")
                if want_np and sq9.count():
                    sq9.first.click(); settle(400)
                    sheet_np = page.locator("#sidebody [data-state=not_published_here]").count() > 0 and page.locator("#sidebody [data-ownrun]").count() > 0
                if r["battery"] == "ani" and not any(v["battery"] == "ani" for v in summ.values()):
                    take("an ANI run"); shot("runs-ani", "3e-runs-ani.png")
                tab("engine")
                page.select_option("#erun", key); settle(500)
                st = page.evaluate("[...document.querySelectorAll('#view [data-b=StateBlock]')].map((e) => e.dataset.state)")
                board = page.locator("#board").count()
                eng_ok = (("not_published_here" in st) if want_np else bool(st)) and not board
                summ[key] = {"battery": r["battery"], "pipeline": r.get("pipeline"), "status": r.get("status"), "cases_drawn": rows,
                             "test_question_sheet": sheet_np, "engine_state": st, "engine_ok": eng_ok, "cases_ok": (rows > 0) if m4ok else True}
                d9[key] = summ[key]
                tab("runs")
            p16, p16_n = [], 0
            for r in runs_idx:
                key = r["key"]
                if key not in published:
                    continue
                P = pipes.get(r.get("pipeline"))
                page.evaluate(f"window.__explorer.loadRun('{key}')")
                core = [k for k in (P or {}).get("boxes", []) if k != "tkaspdma"]
                legacy = (P or {}).get("policy") != "pinned"
                tl = page.evaluate(f"window.__explorer.engineTasks('{key}')")
                tl.sort(key=lambda x: 0 if x.get("probe") else 1)
                # P16: up to eight messages spread over the episodes
                eps = sorted({t["ep"] for t in tl})
                spread = [next(t for t in tl if t["ep"] == ep) for ep in eps[:: max(1, len(eps) // 8)]][:8]
                for t in spread:
                    page.evaluate(f"window.__explorer.openEngine('{key}', '{t['id']}', 0)")
                    page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{t['id']}'; }})()", timeout=120000, polling=250)
                    settle(100)
                    e = page.evaluate("window.__explorer.engine()")
                    if e.get("incomplete"):
                        continue   # P18 checks these
                    p16_n += 1
                    want = set((P or {}).get("columns", [])) - ({"tkaspdma"} if not e["boxes"].get("tkaspdma", {}).get("ran") else set())
                    if e["pipeline"] != r.get("pipeline") or set(e["board"]) != want:
                        p16.append(f"{key}/{t['id']}: page {e['pipeline']}, index {r.get('pipeline')}; board {sorted(e['board'])} vs {sorted(want)}")
                tried, ran_ok, never = 0, True, set(core)
                for t in tl[:80]:
                    page.evaluate(f"window.__explorer.openEngine('{key}', '{t['id']}', 0)")
                    page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{t['id']}'; }})()", timeout=120000, polling=250)
                    n = page.evaluate("window.__explorer.engine().thoughts")
                    for ti in range(n):
                        tried += 1
                        page.evaluate(f"window.__explorer.setStep({ti})"); page.wait_for_timeout(60)
                        e = page.evaluate("window.__explorer.engine()")
                        if not e or e.get("incomplete"):
                            continue
                        filled = lambda k: e["boxes"][k]["shown"] > 0 and (legacy or e["boxes"][k]["shownText"] > 0) and e["boxes"][k]["answer"] > 0
                        full = all(e["boxes"][k]["ran"] and filled(k) for k in core)
                        dig = e.get("digest") or {}
                        never -= {k for k in core if e["boxes"][k]["ran"]}
                        ran_ok = ran_ok and all(filled(k) for k in core if e["boxes"][k]["ran"]) and (legacy or dig.get("compared", 0) == dig.get("matched", 0))
                        if full and (legacy or (dig.get("compared", 0) > 0 and dig.get("compared") == dig.get("matched"))):
                            found[key] = {"pipeline": e["pipeline"], "task": t["id"], "step": ti + 1,
                                          "digests": f"{dig['matched']}/{dig['compared']}" if dig else "none sealed (reasoning stream)"}
                            break
                    if key in found:
                        break
                if key not in found and tried and ran_ok:
                    # a small run in which no single step ran every stage: each box is filled in every step it ran in
                    found[key] = {"pipeline": r.get("pipeline"), "task": None, "step": None, "partial": True,
                                  "digests": f"no step ran every stage; in all {tried} steps each box that ran is filled and the digests match"
                                             + (f"; stages that never ran: {sorted(never)}" if never else "; every stage ran in some step")}
                d9[key] = found.get(key) or f"no step with every box filled in {tried} steps"
            print("engine, per run:", json.dumps(d9))
            ok9b, shots9 = True, {}
            for k0, f0 in found.items():
                if f0.get("partial") or f0["pipeline"] in shots9:
                    continue
                page.evaluate(f"window.__explorer.openEngine('{k0}', '{f0['task']}', {f0['step'] - 1})")
                page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{f0['task']}' && e.ti === {f0['step'] - 1}; }})()", timeout=120000, polling=250)
                settle()
                shot("engine-full", f"2a-engine-{f0['pipeline']}.png")
                judge = next(k for k in pipes[f0["pipeline"]]["columns"] if k in pipes[f0["pipeline"]]["judges"])
                page.locator(f"#view [data-key={judge}]").click(); page.wait_for_timeout(1500)
                okb = "WHAT IT WAS SHOWN" in side().upper() and (page.locator("#sidebody pre").count() > 0 or "not published here" in side())
                shots9[f0["pipeline"]] = okb
                ok9b = ok9b and okb
                take(f"an engine stage box ({f0['pipeline']})")
                shot("engine-stage", f"2b-engine-stage-{f0['pipeline']}.png")
            ok9s = all(v["cases_ok"] and v["test_question_sheet"] and v["engine_ok"] for v in summ.values())
            cond.append(("P9 the engine fills every stage box of its pipeline from the published records; summary-only runs say so",
                         bool(published) and set(found) == published and ok9b and ok9s, f"{json.dumps(d9)[:1500]}; stage sheets {shots9}"))
            cond.append(("P16 every listed run's board matches its detected pipeline",
                         not pipe_bad and not p16 and pipe_n > 0 and p16_n > 0 and all(v["engine_ok"] for v in summ.values()),
                         f"{pipe_n} task files read, {len(pipe_bad)} disagree {pipe_bad[:3]}; {p16_n} messages drawn, {len(p16)} off their board {p16[:3]}"))

            # P6 and P7: open a run through the page's own folder picker
            if a.open_run:
                tab("runs")
                page.locator("#owndoc > summary").click(); settle(200)
                t0 = time.time()
                page.set_input_files("#pickdir", a.open_run)
                page.wait_for_function("(() => { const r = window.__explorer.localRun(); return r && r.key; })()", timeout=900000, polling=1000)
                lr = page.evaluate("window.__explorer.localRun()")
                print(f"opened in the browser in {time.time() - t0:.0f}s: {json.dumps(lr)}")
                ok6 = (s8["exit"] == 0 and s8["failures"] == 0 and lr["failure_count"] == 0 and lr["calls_with_manifest"] == s8["calls"]
                       and lr["call_digests_compared"] == lr["matched"] > 0)
                cond.append(("P6 open a run: the browser's digest check agrees with check_section8.py", ok6,
                             f"page {lr['failure_count']} failures / {lr['calls_with_manifest']} calls; check_section8.py exit {s8['exit']}, {s8['failures']} failures / {s8['calls']} calls"))
                settle()
                shot("runs-local", "3d-runs-opened.png")
                sqs = page.locator(f"#view button[data-pick*='\"run\":\"{lr['key']}\"'][title^='after the correction']")
                ok7, d7 = False, "no test question"
                if sqs.count():
                    sqs.first.click(); settle(300)
                    has_reply = "REPLY" in side().upper()
                    btn = page.locator("#sidebody [data-task]")
                    if btn.count():
                        btn.first.click()
                        page.wait_for_function("(() => { const s = window.__explorer.state(); return s.task && s.task.loaded; })()", timeout=120000, polling=250)
                    view("task")
                    calls = hits("call")
                    judge = next((h for h in calls if any(f"stage {s}" in (h.get("tip") or "") for s in ("fidelity", "govrule", "govrecord", "voice"))), calls[0] if calls else None)
                    if judge:
                        click(judge)
                        page.wait_for_function("(() => { const c = window.__explorer.selectedCall(); return c && c.pending === 0; })()", timeout=180000, polling=500)
                        sc = page.evaluate("window.__explorer.selectedCall()")
                        page.locator("#sidebody details.tech > summary").first.click()
                        t = side()
                        nrows = page.locator("#sidebody [data-b=CardShell].seg").count()
                        det = page.locator("#sidebody .seg details").first
                        det.locator("summary").click()
                        seg_text = det.locator("pre").inner_text()
                        ok7 = has_reply and sc["call_id"] in t and nrows == sc["segments"] > 0 and sc["shown"] > 0 and len(seg_text) > 0 and sc["resolved"] > 0
                        d7 = f"reply shown {has_reply}; call {sc}; {nrows} segment rows"
                        blocks["a call's sheet"] = page.evaluate(BLOCK_JS, ["sidebody"])
                    else:
                        d7 = f"reply shown {has_reply}; no call mark in the message"
                cond.append(("P7 the opened run's test question, message and call open, and a segment resolves to a shipped string", ok7, d7))
                shot("task", "6-call-detail.png")
            else:
                skipped += ["P6 open a run: the browser's digest check agrees with check_section8.py",
                            "P7 the opened run's test question, message and call open, and a segment resolves to a shipped string"]
                view("task"); shot("task", "6-call-detail.png")

            # P8: the drawn views under More
            view("hsl")
            decls = hits("hsl")
            if decls:
                click(decls[0]); settle(300)
            ok8b = bool(decls) and "THE CHECK" in side().upper()
            take("hsl"); shot("hsl", "7-map.png")
            view("policy")
            ov = page.evaluate("window.__explorer.selectedCall()")
            cells = hits("pcell")
            take("policy"); shot("policy", "8-policy.png")
            if cells:
                click(cells[0]); settle(200)
            ok8a = (bool(ov) or not a.open_run) and len(cells) > 0 and "SHOWN" in side().upper()
            view("pack")
            items = [h for h in hits("packitem") if (h.get("item") or {}).get("k") == "accord"]
            ok8c = False
            if items:
                click(items[0])
                page.wait_for_function("(() => { const e = document.getElementById('packtext'); return e && !e.textContent.startsWith('fetching'); })()", timeout=60000, polling=250)
                txt = page.inner_text("#packtext")
                ok8c = "FINGERPRINT MATCHES" in side().upper() and len(txt) > 200 and "is not pack.json" not in txt and "HTTP" not in txt[:40]
            take("pack"); shot("pack", "9-shipped-texts.png")
            cond.append(("P8 policy overlay, map statement and shipped text (fetched from GitHub) open", ok8a and ok8b and ok8c,
                         f"policy {ok8a}, map {ok8b}, shipped text {ok8c}"))
            page_errors = page.evaluate("window.__explorer.errors")

            # P18: traces that began late (crc-v1e section 10) are shown as incomplete, never as digest failures
            p18, p18_n = [], 0
            for f in sorted(glob.glob(os.path.join(a.site, "explorer", "data", "runs", "*", "*.json.gz"))):
                doc18 = json.load(gzip.open(f))
                if "traces" not in doc18:
                    continue
                key18 = os.path.basename(os.path.dirname(f))
                marked = {tr.get("thought_id") for tr in doc18["traces"] if build_bundle.incomplete_reason(tr, tr.get("trace_level"))}
                if not marked:
                    continue
                p18_n += len(marked)
                page.evaluate(f"window.__explorer.loadRun('{key18}')")
                tid18 = doc18["task_id"]
                n_inc, n_th = 0, None
                ti = 0
                while n_th is None or ti < n_th:
                    page.evaluate(f"window.__explorer.openEngine('{key18}', '{tid18}', {ti})")
                    page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{tid18}' && e.ti === {ti}; }})()", timeout=120000, polling=250)
                    e18 = page.evaluate("window.__explorer.engine()")
                    n_th = e18["thoughts"]
                    n_inc += bool(e18.get("incomplete")) and "incomplete" in e18["states"] and not e18["board"]
                    ti += 1
                if n_inc != len(marked):
                    p18.append(f"{key18}/{tid18}: {len(marked)} incomplete by the rule, {n_inc} shown so")
            d18 = f"{p18_n} published traces meet the rule"
            ok18 = not p18
            if a.incomplete_run:
                walk = build_bundle.digest_walk(a.incomplete_run)
                want = {(r["thought"], r["level"]) for r in walk["incomplete_records"]}
                tab("runs")
                if not page.locator("#owndoc[open]").count():
                    page.locator("#owndoc > summary").click(); settle(200)
                before = (page.evaluate("window.__explorer.localRun()") or {}).get("key")
                page.set_input_files("#pickdir", a.incomplete_run)
                page.wait_for_function(f"(() => {{ const r = window.__explorer.localRun(); return r && r.key && r.key !== {json.dumps(before)}; }})()", timeout=900000, polling=1000)
                lr18 = page.evaluate("window.__explorer.localRun()")
                got = {(r["thought"], r["level"]) for r in lr18["incomplete"]}
                shown = []
                for r in {x["thought"]: x for x in lr18["incomplete"]}.values():
                    page.evaluate(f"window.__explorer.openEngine('{lr18['key']}', '{r['task']}', {r['ti']})")
                    page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{r['task']}' && e.ti === {r['ti']}; }})()", timeout=120000, polling=250)
                    settle(200)
                    e18 = page.evaluate("window.__explorer.engine()")
                    shown.append(bool(e18.get("incomplete")) and "incomplete" in e18["states"] and not e18["board"])
                    if len(shown) == 1:
                        take("an incomplete step"); shot("engine-incomplete", "2d-engine-incomplete.png")
                rid = os.path.basename(os.path.normpath(a.incomplete_run))
                fixed = rid != "47494211685" or (walk["failures"] == 0 and dict(walk["incomplete"]) == {"detailed": 1, "full_traces": 1})
                ok18 = ok18 and got == want and lr18["failure_count"] == walk["failures"] and all(shown) and len(shown) == len({t for t, _ in want}) and fixed
                d18 += (f"; {rid}: build {walk['failures']} digest failures, incomplete {dict(walk['incomplete'])}; page {lr18['failure_count']} failures, "
                        f"{len(got)} incomplete (equal to the rule's: {got == want}); {sum(shown)} of {len(shown)} steps show the incomplete StateBlock and no board")
            else:
                skipped.append("P18 with --incomplete-run: a run with an incomplete trace opened from disk")
            cond.append(("P18 every trace that began late is shown as incomplete, not as a digest failure", ok18, d18 + (f"; {p18[:3]}" if p18 else "")))

            # P19: the lines between steps (trace format 4.0.0), recomputed from the published traces
            ablated = set(json.load(open(os.path.join(a.site, "explorer", "data", "pack", "pack.json")))["policy"].get("ablated_stages") or [])
            p19, n19, legacy19, shot19 = [], 0, 0, None
            for r in runs_idx:
                key = r["key"]
                if key not in published:
                    continue
                page.evaluate(f"window.__explorer.loadRun('{key}')")
                tl = page.evaluate(f"window.__explorer.engineTasks('{key}')")
                eps = sorted({t["ep"] for t in tl})
                spread = [next(t for t in tl if t["ep"] == ep) for ep in eps[:: max(1, len(eps) // 6)]][:6]
                for t in spread:
                    tfile = ((json.load(open(os.path.join(a.site, "explorer", "data", "runs", f"{key}.json"))).get("tasks") or {}).get(t["id"]) or {}).get("file") or f"{key}/{t['id']}.json.gz"
                    tf = os.path.join(a.site, "explorer", "data", "runs", tfile)
                    traces = (json.load(gzip.open(tf)).get("traces") or []) if r.get("pipeline") == "2-1-1-3" and os.path.exists(tf) else []
                    for ti in range(t["thoughts"]):
                        page.evaluate(f"window.__explorer.openEngine('{key}', '{t['id']}', {ti})")
                        page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{t['id']}' && e.ti === {ti}; }})()", timeout=120000, polling=250)
                        if page.evaluate("window.__explorer.engine()").get("incomplete"):
                            continue
                        page.wait_for_function("window.__explorer.connectors() !== null", timeout=60000, polling=100)
                        c = page.evaluate("window.__explorer.connectors()")
                        if r.get("pipeline") != "2-1-1-3" or c.get("format") != "4.0.0":
                            legacy19 += 1
                            if c["buttons"] or c["rows"] or c["conns"]:
                                p19.append(f"{key}/{t['id']}/{ti}: a {r.get('pipeline')} step in format {c.get('format')!r} draws lines")
                            continue
                        n19 += 1
                        if c["buttons"] != 4 or c["rows"] != 4 or len(c["conns"]) != 4:
                            p19.append(f"{key}/{t['id']}/{ti}: {c['buttons']} lines, {c['rows']} phone rows, {len(c['conns'])} models")
                        for cm in c["conns"]:
                            p19 += [f"{key}/{t['id']}/{ti} {cm['id']}: {b}" for b in expect19(traces, c["thought"], cm, ablated)]
                        if shot19 is None and any(cm["boxes"] and any(b["earlier"] for b in cm["boxes"]) for cm in c["conns"]):
                            shot19 = (key, t["id"], ti)
            ok19s = True
            if shot19:
                page.evaluate(f"window.__explorer.openEngine('{shot19[0]}', '{shot19[1]}', {shot19[2]})")
                page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{shot19[1]}' && e.ti === {shot19[2]}; }})()", timeout=120000, polling=250)
                settle(300)
                page.locator("#board [data-conn=c3]").click(); settle(400)
                ok19s = "WHAT CROSSED FROM THE DRAFTER TO THE JUDGES" in side().upper() and page.locator("#board [data-conn=c3].on").count() == 1
                take("a line between steps"); shot("engine-lines", "2e-engine-lines.png")
            d19 = f"{n19} steps in format 4.0.0 checked line by line against their traces, {len(p19)} differences {p19[:3]}; {legacy19} steps of other pipelines or formats draw none; the opened line's sheet {ok19s}"
            ok19 = n19 > 0 and not p19 and ok19s and shot19 is not None
            if a.generic_run:
                gtr = {}
                for f in sorted(glob.glob(os.path.join(a.generic_run, "**", "*.json"), recursive=True)):
                    o = json.load(open(f))
                    ts = [e.get("trace") for e in o["events"] if isinstance(e, dict)] if isinstance(o, dict) and isinstance(o.get("events"), list) else [o] if isinstance(o, dict) and "components" in o else []
                    for tr in ts:
                        if isinstance(tr, dict):
                            gtr[tr.get("thought_id")] = tr
                tab("runs")
                if not page.locator("#owndoc[open]").count():
                    page.locator("#owndoc > summary").click(); settle(200)
                before = (page.evaluate("window.__explorer.localRun()") or {}).get("key")
                page.set_input_files("#pickdir", a.generic_run)
                page.wait_for_function(f"(() => {{ const r = window.__explorer.localRun(); return r && r.key && r.key !== {json.dumps(before)}; }})()", timeout=300000, polling=500)
                gk = page.evaluate("window.__explorer.localRun()")["key"]
                g_bad, g_n, g_v = [], 0, 0
                for t in page.evaluate(f"window.__explorer.engineTasks('{gk}')"):
                    for ti in range(t["thoughts"]):
                        page.evaluate(f"window.__explorer.openEngine('{gk}', '{t['id']}', {ti})")
                        page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{t['id']}' && e.ti === {ti}; }})()", timeout=120000, polling=250)
                        page.wait_for_function("window.__explorer.connectors() !== null", timeout=60000, polling=100)
                        c = page.evaluate("window.__explorer.connectors()")
                        g_n += 1
                        if c["level"] != "generic" or c["format"] != "4.0.0" or len(c["conns"]) != 4:
                            g_bad.append(f"{t['id']}/{ti}: level {c['level']}, format {c['format']}, {len(c['conns'])} lines")
                            continue
                        tr = gtr.get(c["thought"]) or {}
                        crs = [(list(x["data"]["verdict_read_stages"]), list(x["data"].get("verdict_read_calls") or [])) for x in tr.get("components", [])
                               if x.get("event_type") == "CONSCIENCE_RESULT" and (x.get("data") or {}).get("verdict_read_stages")]
                        for cm in c["conns"]:
                            if cm["verdicts"]:
                                got = (cm["verdict"]["stages"], cm["verdict"]["calls"]) if cm["verdict"] else None
                                if (got is None and crs) or (got is not None and got not in crs):
                                    g_bad.append(f"{t['id']}/{ti}: verdict read {got} vs the trace's {crs}")
                                g_v += bool(got)
                                continue
                            if cm["manifests"] or cm["boxes"]:
                                g_bad.append(f"{t['id']}/{ti} {cm['id']}: lists what the level does not hold")
                            page.evaluate(f"window.__explorer.openConn('{cm['id']}')"); page.wait_for_timeout(150)
                            if not page.locator("#sidebody [data-b=StateBlock][data-state=empty]").count():
                                g_bad.append(f"{t['id']}/{ti} {cm['id']}: no StateBlock")
                        if g_n == 1:
                            page.evaluate("window.__explorer.openConn('c1')"); settle(300)
                            take("a line on a generic trace"); shot("engine-generic", "2f-engine-generic-line.png")
                ok19 = ok19 and g_n > 0 and not g_bad
                d19 += f"; generic: {g_n} steps, {g_v} verdict reads equal to the trace's, {len(g_bad)} problems {g_bad[:3]}"
            else:
                skipped.append("P19 with --generic-run: real traces kept at generic, opened from disk")
            # the phone: the lines are rows that open in place
            if shot19:
                ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, has_touch=True, is_mobile=True)
                mp = ctx.new_page()
                mp.on("pageerror", lambda e: errors.append(str(e)))
                mp.goto(url + "?view=engine", wait_until="load")
                mp.wait_for_function("window.__explorer && window.__explorer.ready", timeout=60000, polling=250)
                mp.evaluate(f"window.__explorer.openEngine('{shot19[0]}', '{shot19[1]}', {shot19[2]})")
                mp.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{shot19[1]}'; }})()", timeout=120000, polling=250)
                mp.wait_for_timeout(600)
                rows = mp.evaluate("""[...document.querySelectorAll('#board details.conn-m')].filter(d => d.checkVisibility()).map(d => { const s = d.querySelector(':scope > summary').getBoundingClientRect(); return { h: s.height, w: s.width, t: d.querySelector(':scope > summary').innerText }; })""")
                first_row = mp.locator("#board details.conn-m").first
                first_row.scroll_into_view_if_needed(); first_row.locator(":scope > summary").click(); mp.wait_for_timeout(400)
                opened = mp.evaluate("(() => { const d = document.querySelector('#board details.conn-m'); return d.open && d.innerText.length > 40; })()")
                mp.screenshot(path=os.path.join(a.shots, "m390-engine-lines.png"))
                ctx.close()
                okp = bool(rows) and all(x["h"] >= 44 for x in rows) and opened
                ok19 = ok19 and okp
                d19 += f"; phone 390x844: {len(rows)} line rows visible on the first column, heights {[round(x['h']) for x in rows]}, opens in place {opened}"
            cond.append(("P19 the lines between steps (format 4.0.0) say what crossed them, read from the trace; a generic record says it does not hold it", ok19, d19))

            # P20: the Overview is built around Security, Privacy and Safety
            tab("eco")
            pil = page.evaluate("""[...document.querySelectorAll('#view .pillar')].map(p => ({ id: p.id, h: p.querySelector('.card-t').innerText.trim(), text: (p.querySelector(':scope > p') || {}).innerText || '',
              out: [...p.querySelectorAll('a[href]')].map(x => x.href), go: [...p.querySelectorAll('[data-goto]')].map(b => b.dataset.goto) }))""")
            p20 = []
            if [x["h"].lower() for x in pil] != ["security", "privacy", "safety"]:
                p20.append(f"pillars {[x['h'] for x in pil]}")
            for x in pil:
                if not x["out"] or not set(x["out"]) <= PILLAR_200:
                    p20.append(f"{x['h']}: links out {sorted(set(x['out']) - PILLAR_200) or 'none'}")
                if not x["go"] or len(x["text"].split()) < 12:
                    p20.append(f"{x['h']}: {len(x['go'])} links in, {len(x['text'].split())} words")
                for v in x["go"]:
                    tab("eco")
                    page.locator(f"#{x['id']} [data-goto={v}]").first.click(); settle(400)
                    if page.evaluate("window.__explorer.view") != v:
                        p20.append(f"{x['h']}: the link to {v} opened {page.evaluate('window.__explorer.view')}")
            tab("eco")
            fr = page.evaluate("""(() => { const f = document.getElementById('cewp'); if (!f) return null;
              return { title: f.querySelector(':scope > .card-t').innerText, layers: f.querySelectorAll('.layer').length,
                out: [...f.querySelectorAll('a[href]')].map(x => x.href).filter(h => !f.querySelector('.layer') || ![...f.querySelectorAll('.layer a[href]')].some(y => y.href === h)) }; })()""")
            if not fr or "CEWP" not in fr["title"] or fr["layers"] != 5 or not fr["out"] or not set(fr["out"]) <= CEWP_200:
                p20.append(f"CEWP frame {fr}")
            # the Standards block: closed at first, its links in the set that answered 200, its limit said; the security
            # and privacy pillars point to it, and the pointer opens it
            sd = page.evaluate("""(() => { const d = document.getElementById('d-standards'); if (!d) return null;
              return { closed: !d.open, text: d.textContent.replace(/\\s+/g, ' '), out: [...d.querySelectorAll('a[href]')].map(x => x.href),
                ptr: ['security', 'privacy', 'safety'].map(id => !!document.querySelector('#pillar-' + id + ' [data-std]')) }; })()""")
            need_sd = {DTK + "draft-moore-scitt-ciris-ceg/", DTK + "draft-moore-scitt-ciris-trace/", DTK + "draft-moore-scitt-ciris-trace-context/",
                       DTK + "draft-moore-scitt-ciris-ceg/referencedby/", DTK + "draft-mih-scitt-common-layer/"}
            if (not sd or not sd["closed"] or not set(sd["out"]) <= STANDARDS_200 or not need_sd <= set(sd["out"])
                    or "none is a working-group document" not in sd["text"] or "no outside draft cites the two trace drafts" not in sd["text"]
                    or sd["ptr"] != [True, True, False]):
                p20.append(f"Standards block {sd and {k: v for k, v in sd.items() if k != 'text'}}")
            else:
                page.locator("#pillar-security details.tech > summary").first.click(); settle(200)
                page.locator("#pillar-security [data-std]").first.click(); settle(600)
                if not page.evaluate("document.getElementById('d-standards').open"):
                    p20.append("the pointer in the security pillar did not open the Standards block")
                else:
                    take("the Standards block"); shot("eco-standards", "1d-overview-standards.png")
                page.evaluate("document.getElementById('d-standards').open = false; document.querySelectorAll('#view .pillar details.tech').forEach(d => d.open = false)")
            cond.append(("P20 the Overview is built around Security, Privacy and Safety, each linking out (200) and into the explorer; CEWP frames the five layers", not p20 and len(pil) == 3,
                         f"{len(pil)} pillars, {sum(len(x['out']) for x in pil)} links out, {sum(len(x['go']) for x in pil)} links in; CEWP frame {fr and (fr['layers'], len(fr['out']))}; problems {p20}"))

            # P13, the phone: its own layout, at two sizes; P15 on the first
            ph_extra = {}
            for (pw, phh) in PHONES:
                ctx = browser.new_context(viewport={"width": pw, "height": phh}, device_scale_factor=2, has_touch=True, is_mobile=True)
                mp = ctx.new_page()
                mp.on("pageerror", lambda e: errors.append(str(e)))
                mp.on("console", lambda m: consoles.append((m.type, m.text)))
                mp.goto(url, wait_until="load")
                mp.wait_for_function("window.__explorer && window.__explorer.ready", timeout=60000, polling=250)
                tag = f"{pw}x{phh}"
                for v in TABS:
                    mp.locator(f"#tabs button[data-view='{v}']").click(); mp.wait_for_timeout(500)
                    if v == "engine":
                        mp.wait_for_function("(() => { const e = window.__explorer.engine(); return e && e.task; })()", timeout=120000, polling=250)
                        mp.wait_for_timeout(600)
                    r = mp.evaluate(PHONE_JS)
                    mp.screenshot(path=os.path.join(a.shots, f"m{pw}-{v}.png"))
                    mp.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)"); mp.wait_for_timeout(200)
                    r["tabs_fixed_end"] = mp.evaluate(PHONE_JS)["tabs_fixed"]
                    mp.evaluate("window.scrollTo(0, 0)")
                    phone[f"{tag} {v}"] = r
                    if pw == PHONES[0][0] and v != "more":            # P15
                        titles = mp.evaluate(TITLES_JS)
                        for t in titles:
                            if t["inOwn"]:
                                continue
                            got = mp.evaluate(TITLE_SHEET_JS, t["i"]); mp.wait_for_timeout(700)
                            sheet = mp.evaluate("document.getElementById('sidebody').textContent.toLowerCase()") if got else ""
                            words = re.findall(r"[a-z0-9]{3,}", t["title"].lower())
                            if not got or not all(w in sheet for w in words):
                                hover_only.append(f"{v}: {t['title']!r}")
                            if mp.evaluate("document.body.classList.contains('sheet-open')"):
                                mp.locator("#sheetclose").click(); mp.wait_for_timeout(300)
                            hover_checked.append(f"{v}: {t['title']}")
                # the bottom sheet: open by a pick, close by Close, close by a swipe on its handle
                mp.locator("#tabs button[data-view='eco']").click(); mp.wait_for_timeout(400)
                mp.locator("#view [data-pick*='\"id\":\"server\"']").first.click(); mp.wait_for_timeout(500)
                opened = mp.evaluate(SHEET_JS)
                mp.screenshot(path=os.path.join(a.shots, f"m{pw}-eco-sheet.png"))
                mp.locator("#sheetclose").click(); mp.wait_for_timeout(400)
                closed_btn = not mp.evaluate(SHEET_JS)["open"]
                mp.locator("#view [data-pick*='\"id\":\"agent\"']").first.click(); mp.wait_for_timeout(500)
                hb = mp.locator("#side .sheet-head").bounding_box()
                cdp = ctx.new_cdp_session(mp)
                x0, y0 = hb["x"] + hb["width"] / 2, hb["y"] + hb["height"] / 2
                cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x0, "y": y0}]})
                for k in range(1, 9):
                    cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x0, "y": y0 + k * 25}]})
                cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
                mp.wait_for_timeout(500)
                closed_swipe = not mp.evaluate(SHEET_JS)["open"]
                # the Engine: one stage at a time, the strip, a swipe, one "Change message" row
                mp.locator("#tabs button[data-view='engine']").click(); mp.wait_for_timeout(500)
                eng = mp.evaluate("""() => { const b = document.getElementById('board'), cols = [...b.querySelectorAll(':scope > [data-b=CardShell].col')];
                  const chg = document.getElementById('chg');
                  return { strip: document.querySelectorAll('#estrip [data-ecol]').length, cols: cols.length, one: cols.every(c => Math.abs(c.getBoundingClientRect().width - b.clientWidth) < 6),
                    chg_closed: !!chg && !chg.open && chg.querySelector('summary').checkVisibility() && !document.getElementById('erun').checkVisibility() }; }""")
                mp.locator("#estrip [data-ecol='2']").click(); mp.wait_for_timeout(900)
                tapj = mp.evaluate("""() => { const b = document.getElementById('board'), c = b.querySelectorAll(':scope > .col')[2];
                  return { col: window.__explorer.layout().col, at: Math.abs(c.getBoundingClientRect().left - b.getBoundingClientRect().left) < 8,
                    on: document.querySelector('#estrip .on') && document.querySelector('#estrip .on').dataset.ecol }; }""")
                bb = mp.locator("#board").bounding_box()
                sx, sy = bb["x"] + bb["width"] * 0.8, bb["y"] + 40
                cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": sx, "y": sy}]})
                for k in range(1, 11):
                    cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": sx - k * bb["width"] * 0.07, "y": sy}]})
                cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
                mp.wait_for_timeout(1200)
                swj = mp.evaluate("""() => ({ col: window.__explorer.layout().col, on: document.querySelector('#estrip .on') && document.querySelector('#estrip .on').dataset.ecol })""")
                mp.screenshot(path=os.path.join(a.shots, f"m{pw}-engine-judges.png"))
                mp.locator("#estrip [data-ecol='2']").click(); mp.wait_for_timeout(700)
                mp.locator("#view [data-key=fidelity]").click(); mp.wait_for_timeout(1200)
                eng_sheet = mp.evaluate(SHEET_JS)
                mp.screenshot(path=os.path.join(a.shots, f"m{pw}-engine-stage.png"))
                ph_extra[tag] = {"sheet_opened": opened, "closed_by_close": closed_btn, "closed_by_swipe": closed_swipe, "engine": eng, "strip_tap": tapj, "swipe": swj, "engine_sheet": eng_sheet}
                ctx.close()

            # P14: deep links land as a tab click does; the divider; Close and the rail
            for (dw, dh) in [(1440, 900), (1920, 1080)]:
                ctx = browser.new_context(viewport={"width": dw, "height": dh}, device_scale_factor=1)
                pa = ctx.new_page(); pa.goto(url, wait_until="load")
                pa.wait_for_function("window.__explorer && window.__explorer.ready", timeout=60000, polling=250)
                for v in TABS:
                    pa.locator(f"#tabs button[data-view='{v}']").click(); pa.wait_for_timeout(600)
                    la = pa.evaluate("window.__explorer.layout()")
                    pb = ctx.new_page(); pb.on("pageerror", lambda e: errors.append(str(e)))
                    pb.goto(url + f"?view={v}", wait_until="load")
                    pb.wait_for_function("window.__explorer && window.__explorer.ready", timeout=60000, polling=250)
                    if v == "engine":
                        pb.wait_for_function("(() => { const e = window.__explorer.engine(); return e && e.task; })()", timeout=120000, polling=250)
                    pb.wait_for_timeout(600)
                    lb = pb.evaluate("window.__explorer.layout()")
                    same = all(la[k] == lb[k] for k in ("open",)) and la["side"]["w"] == lb["side"]["w"] and la["view"]["w"] == lb["view"]["w"]
                    deep[f"{dw}x{dh} {v}"] = {"same": same, "tab": [la["open"], la["side"]["w"], la["view"]["w"]], "link": [lb["open"], lb["side"]["w"], lb["view"]["w"]]}
                    if v == "engine":
                        pb.screenshot(path=os.path.join(a.shots, f"0-deeplink-engine-{dw}.png"))
                    pb.close()
                if dw == 1440:
                    pa.locator("#tabs button[data-view='engine']").click()
                    pa.wait_for_function("(() => { const e = window.__explorer.engine(); return e && e.task; })()", timeout=120000, polling=250)
                    pa.locator("#view [data-key=idma]").click(); pa.wait_for_timeout(700)
                    w0 = pa.evaluate("window.__explorer.layout().side.w")
                    db = pa.locator("#divider").bounding_box()
                    pa.mouse.move(db["x"] + db["width"] / 2, db["y"] + db["height"] / 2); pa.mouse.down()
                    for k in range(1, 13):
                        pa.mouse.move(db["x"] + db["width"] / 2 - k * 10, db["y"] + db["height"] / 2)
                    pa.mouse.up(); pa.wait_for_timeout(400)
                    w1 = pa.evaluate("window.__explorer.layout().side.w")
                    pa.screenshot(path=os.path.join(a.shots, "2c-engine-sheet-widened.png"))
                    pa.reload(wait_until="load")
                    pa.wait_for_function("window.__explorer && window.__explorer.ready", timeout=60000, polling=250)
                    pa.wait_for_function("(() => { const e = window.__explorer.engine(); return e && e.task; })()", timeout=120000, polling=250)
                    pa.locator("#view [data-key=idma]").click(); pa.wait_for_timeout(700)
                    w2 = pa.evaluate("window.__explorer.layout().side.w")
                    pa.locator("#sheetclose").click(); pa.wait_for_timeout(400)
                    lc = pa.evaluate("window.__explorer.layout()")
                    pa.locator("#rail").click(); pa.wait_for_timeout(400)
                    lo = pa.evaluate("window.__explorer.layout()")
                    divider = {"before": w0, "dragged": w1, "after_reload": w2, "closed": [lc["open"], lc["side"]["w"]], "rail_opens": lo["open"]}
                ctx.close()
            browser.close()
    finally:
        srv.terminate()
        srv.wait()
    console_errors = [t for k, t in consoles if k == "error"]
    cond.append(("P1 no console error, page error or failed request", not errors and not console_errors and not failed and not page_errors,
                 f"errors {errors[:3]} console {console_errors[:3]} failed {failed[:3]} page {page_errors[:3]}"))
    cond.append(("P5 published data is what may be published", not audit, f"audit {audit[:5]}"))
    cond.append(("P17 no battery text other than Market 4's is published", not bat_bad and (bat_n > 0 or not a.battery_text),
                 f"{len(bat_bad)} problems {bat_bad[:5]}; {bat_n} ANI question and reply strings compared"))
    blank = {v: r for v, r in views.items() if (r["kind"] == "drawn" and not (r["nonblank"] >= 0.03 and r["records"] >= 50 and r["hits"] > 0) and not (v == "task" and not a.open_run))
             or (r["kind"] == "blocks" and not (r["chars"] > 40 and r["picks"] > 0))}
    cond.append(("P2 every view renders non-blank", set(TABS) | {"hsl", "policy", "pack", "task"} <= set(views) and not blank, json.dumps(blank)))
    names = member_names(data)
    raw = []
    for label, ct in chrome.items():
        for txt in [ct["side"], ct.get("bar", ""), ct.get("view", ""), ct.get("foot", "")] + ct["canvas"]:
            for n in names:
                if re.search(r"(?<![\w.])" + re.escape(n) + r"(?![\w])", txt):
                    raw.append(f"{label}: {n!r} in {txt[:80]!r}")
            for g in GLOSSARY_ORIGINALS + [READER_RE.pattern]:
                m = re.search(g, txt)
                if m:
                    i = m.start()
                    raw.append(f"{label}: {m.group(0)!r} in {txt[max(0, i - 40):i + 40]!r}")
    cond.append(("P11 the page's own words use no raw member name, no glossary original and no reader as a stage", not raw and len(chrome) >= 20,
                 f"{len(raw)} hits: {raw[:6]}; {len(names)} names; screens read {len(chrome)}"))
    bad12 = {k: v for k, v in blocks.items() if v}
    cond.append(("P12 the page is built from its blocks only", not bad12 and len(blocks) >= 20, json.dumps(bad12)[:600]))
    over = {v: f["words"] for v, f in first.items() if f["words"] > WORD_LIMIT[v]}
    clip = {v: f["clipped"] for v, f in first.items() if f["clipped"]}
    sheet = {v: f["sheet_extra"] for v, f in first.items() if f["sheet_extra"]}
    ph = {v: x for v, x in phone.items() if not (x["view_w"] >= x["vw"] - 1 and x["tabs_fixed"] and x["tabs_fixed_end"] and x["sheet_closed"] and not x["overflow_x"] and not x["small"])}
    phx = {}
    for tag, x in ph_extra.items():
        bad_x = []
        so = x["sheet_opened"]
        if not (so["open"] and abs(so["bottom"] - so["vh"]) <= 2 and so["top"] < so["vh"] and not so["small"]): bad_x.append(f"sheet {so}")
        if not x["closed_by_close"]: bad_x.append("Close did not close")
        if not x["closed_by_swipe"]: bad_x.append("a swipe did not close")
        e = x["engine"]
        if not (e["strip"] == 4 and e["cols"] == 4 and e["one"] and e["chg_closed"]): bad_x.append(f"engine {e}")
        if not (x["strip_tap"]["col"] == 2 and x["strip_tap"]["at"] and x["strip_tap"]["on"] == "2"): bad_x.append(f"strip tap {x['strip_tap']}")
        if not (x["swipe"]["col"] == 3 and x["swipe"]["on"] == "3"): bad_x.append(f"swipe {x['swipe']}")
        es = x["engine_sheet"]
        if not (es["open"] and abs(es["bottom"] - es["vh"]) <= 2 and not es["small"]): bad_x.append(f"engine sheet {es}")
        if bad_x: phx[tag] = bad_x
    cond.append(("P13 first screens: nothing clipped, the sheet a rail, words under the limits; the phone's own layout at 390x844 and 360x780",
                 set(first) == set(TABS) and len(phone) == len(TABS) * len(PHONES) and len(ph_extra) == len(PHONES) and not over and not clip and not sheet and not ph and not phx,
                 f"over {over}; clipped {clip}; sheet {sheet}; phone {json.dumps(ph)[:500]}; phone sheet and engine {json.dumps(phx)[:600]}"))
    dbad = {k: v for k, v in deep.items() if not v["same"]}
    ok14 = (len(deep) == 2 * len(TABS) and not dbad and divider and abs(divider["dragged"] - divider["before"] - 120) <= 4
            and divider["after_reload"] == divider["dragged"] and divider["closed"][0] is False and divider["closed"][1] <= 56 and divider["rail_opens"])
    cond.append(("P14 deep links land as a tab click; the divider drags and is remembered; Close folds to the rail", ok14, f"deep {json.dumps(dbad)[:300]}; divider {divider}"))
    cond.append(("P15 nothing is told only on hover", not hover_only, f"{len(hover_only)} hover-only: {hover_only[:5]}; checked {len(hover_checked)}"))
    print(f"\nGPU: {gpu}")
    print("first screen words (limit): " + ", ".join(f"{v} {first[v]['words']} ({WORD_LIMIT[v]})" for v in TABS if v in first))
    print("phone: " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "small" or vv} for k, v in phone.items()}))
    print("phone sheet and engine: " + json.dumps(ph_extra))
    print("deep links: " + json.dumps(deep)); print("divider: " + json.dumps(divider)); print(f"titles checked on a phone: {len(hover_checked)}")
    for v, r in views.items():
        print(f"  {v:16s} " + (f"drawn: non-blank {r['nonblank']:.3f}  records {r['records']}  marks {r['hits']}" if r["kind"] == "drawn" else f"blocks: {r['chars']} characters, {r['picks']} pickable") + f"  -> {r['shot']}")
    bad = 0
    for name, ok, detail in sorted(cond, key=lambda c: int(re.match(r"P(\d+)", c[0]).group(1))):
        print(("  PASS " if ok else "  FAIL ") + name + ("" if ok else f"  -- {detail}"))
        bad += 0 if ok else 1
    for name in skipped:
        print("  SKIPPED " + name + "  -- no --open-run given")
    print(("\nall pass conditions hold" + (f" ({len(skipped)} skipped)" if skipped else "")) if not bad else f"\n{bad} pass condition(s) FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
