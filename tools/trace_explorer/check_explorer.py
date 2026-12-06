#!/usr/bin/env python3
"""Headless check of the explorer page as published (Python + Playwright).

  python3 check_explorer.py --open-run <run dir> --shots <dir> [--site docs] [--channel chrome]

Without --open-run, P6 and P7 are reported SKIPPED (not passed) and the overlay part of P8 is not required.

It serves --site (RATCHET's docs/, as GitHub Pages serves it) on a free local port, opens /explorer/ in headless
Chromium, uses every view, and opens --open-run's files through the page's own folder picker, as a reader would.
The page fetches the pack's files from GitHub at the pinned commit, so the check needs the network. The server it
starts is stopped before it exits. It writes nothing under --site.

Pass conditions, stated before the first run (P12 and P13 added 2026-12-05 with the sparse layout):
  P1  no console error, no uncaught page error and no failed request (HTTP 400 or over) while the page is used.
  P2  every view renders non-blank: a view built from blocks (Overview, Engine, Test runs, Markets, More) has text
      and at least one pickable item; a drawn view (under More) has at least 3% of its canvas's pixels differing
      from the background, at least 50 holon-draw records in the frame, and at least one pickable mark.
  P3  the Overview lists the nine parts of the stack (Client, Agent, Server, Leviculum, Edge, Kernel, Persist,
      Constitution, Verify) and the three ways it is checked; a real click on the Server opens its sheet with its
      code link (github.com/CIRISAI/CIRISServer); its visible words name no release version or "candidate".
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
      browser with no mismatch; a real click on a stage box opens a sheet with what it was shown, with text. For each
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
      Document, Action, Choice, GraphView): in the view, the sheet and the footer, every element is a block
      (data-b names one of them) or plain text markup inside a block (p, span, b, i, em, strong, a, code, pre, br,
      summary, small, h2, h3, ul, li), a select inside a Choice, a file input inside an Action, or anything inside a
      GraphView; at the view's top level only blocks, its h2 and a hint line. Every StateBlock names one state
      (loading, populated, empty, error, not published here). Read on every first screen and every sheet opened.
  P13 the first screen of each tab (Overview, Engine, Test runs, Markets, More), at 1440x900: no element's text is
      clipped (overflow hidden or an ellipsis with scrollWidth over clientWidth); the sheet holds only its one
      hint line and closed Documents; the visible words of the view and the sheet are at most: Overview 150,
      Engine 150, Test runs 120, Markets 250, More 80. At 390x844 (a phone) each tab is one column: the view spans
      the screen and the sheet sits below it.
"""
import argparse, contextlib, glob, gzip, json, os, re, socket, subprocess, sys, time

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
WORD_LIMIT = {"eco": 150, "engine": 150, "runs": 120, "markets": 250, "more": 80}
TABS = ["eco", "engine", "runs", "markets", "more"]
# the page's blocks, and what it checks: P12 (elements), P13 (first screen)
BLOCK_JS = """(roots) => {
  const B = new Set(window.__explorer.BLOCKS), TXT = new Set(["P","SPAN","B","I","EM","STRONG","A","CODE","PRE","BR","SUMMARY","SMALL","H2","H3","UL","LI"]);
  const STATES = new Set(["loading","populated","empty","error","not_published_here"]);
  const bad = [];
  for (const id of roots) {
    const root = document.getElementById(id);
    if (!root || root.closest("[hidden]")) continue;
    for (const el of root.querySelectorAll("*")) {
      const b = el.dataset.b, tag = el.tagName, up = el.parentElement.closest("[data-b]");
      const inRoot = up && root.contains(up) ? up : root.closest("[data-b]");     // the sheet's body sits in its Sheet
      if (el.closest("[data-b=GraphView]") && el.closest("[data-b=GraphView]") !== el) continue;
      if (b) { if (!B.has(b)) bad.push(id + ": data-b " + b); if (b === "StateBlock" && !STATES.has(el.dataset.state)) bad.push(id + ": StateBlock state " + el.dataset.state); continue; }
      if ((tag === "SELECT" || tag === "OPTION") && el.closest("[data-b=Choice]")) continue;
      if (tag === "INPUT" && el.closest("[data-b=Action]")) continue;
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
  const side = document.getElementById("sidebody");
  const extra = [...side.children].filter((c) => !(c.matches("p.hint") || (c.matches("details") && !c.open))).map((c) => c.tagName + "." + c.className);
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


def member_names(data):
    """The raw names the page's own words must not use: from one published task file of each run."""
    names = {"output_of"}
    for d in sorted(glob.glob(os.path.join(data, "runs", "*", ""))):
        fs = sorted(glob.glob(os.path.join(d, "*.json.gz")))[:3]
        for f in fs:
            doc = json.loads(gzip.open(f).read())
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
    runs_idx = json.load(open(os.path.join(data, "runs", "index.json")))
    published = {r["key"] for r in runs_idx if (r.get("traces") or {}).get("level")}
    for r in runs_idx:
        conf = (srcs.get("runs") or {}).get(str(r.get("run_id") or r["key"])) or {}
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
                    views[v] = {"kind": "blocks", "chars": len(page.inner_text("#view")), "picks": page.locator("#view [data-pick]").count(), "shot": path}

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
            cond.append(("P3 the overview lists the stack and the checks, and opens the Server", ids == want and ok3 and not ver,
                         f"listed {ids}; server link {ok3}; version words {ver}"))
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

            # P10: a published run's test question, by a real click
            tab("runs")
            run0 = page.evaluate("window.__explorer.state().runA")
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

            # P9: the engine, from the published traces; the summaries say "not published here"
            core = ["pdma", "idma", "aspdma", "second", "voice", "fidelity", "govrule", "govrecord"]
            found, d9, summ = {}, {}, {}
            for r in runs_idx:
                key = r["key"]
                page.evaluate(f"window.__explorer.loadRun('{key}')")
                if key not in published:
                    tab("runs")
                    page.select_option("#runA", key); settle(500)
                    rows = page.locator("#view .grid [data-b=ItemRow]").count()
                    page.locator(f"#view button[data-pick*='\"run\":\"{key}\"']").first.click(); settle(400)
                    sheet_np = page.locator("#sidebody [data-state=not_published_here]").count() > 0 and page.locator("#sidebody [data-ownrun]").count() > 0
                    if key == runs_idx[-1]["key"]:
                        take("a summary-only run's test question"); shot("runs-arm", "3b-runs-summary-only.png")
                    tab("engine")
                    page.select_option("#erun", key); settle(500)
                    eng_np = page.locator("#view [data-state=not_published_here]").count() > 0
                    summ[key] = {"cases_drawn": rows, "test_question_sheet": sheet_np, "engine": eng_np}
                    d9[key] = summ[key]
                    continue
                tl = page.evaluate(f"window.__explorer.engineTasks('{key}')")
                tl.sort(key=lambda x: 0 if x.get("probe") else 1)
                tried = 0
                for t in tl[:60]:
                    page.evaluate(f"window.__explorer.openEngine('{key}', '{t['id']}', 0)")
                    page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{t['id']}'; }})()", timeout=120000, polling=250)
                    n = page.evaluate("window.__explorer.engine().thoughts")
                    for ti in range(n):
                        tried += 1
                        page.evaluate(f"window.__explorer.setStep({ti})"); page.wait_for_timeout(60)
                        e = page.evaluate("window.__explorer.engine()")
                        if not e:
                            continue
                        full = all(e["boxes"][k]["ran"] and e["boxes"][k]["shown"] > 0 and e["boxes"][k]["shownText"] > 0 and e["boxes"][k]["answer"] > 0 for k in core)
                        dig = e.get("digest") or {}
                        if full and dig.get("compared", 0) > 0 and dig.get("compared") == dig.get("matched"):
                            found[key] = {"task": t["id"], "step": ti + 1, "digests": f"{dig['matched']}/{dig['compared']}"}
                            break
                    if key in found:
                        break
                d9[key] = found.get(key) or f"no step with every box filled in {tried} steps"
            print("engine, per run:", json.dumps(d9))
            ok9b = False
            k0 = next((r["key"] for r in runs_idx if r["key"] in found), None)
            if k0:
                f0 = found[k0]
                page.evaluate(f"window.__explorer.openEngine('{k0}', '{f0['task']}', {f0['step'] - 1})")
                page.wait_for_function(f"(() => {{ const e = window.__explorer.engine(); return e && e.task === '{f0['task']}' && e.ti === {f0['step'] - 1}; }})()", timeout=120000, polling=250)
                settle()
                shot("engine-full", "2a-engine-all-boxes.png")
                page.locator("#view [data-key=fidelity]").click(); page.wait_for_timeout(1500)
                ok9b = "WHAT IT WAS SHOWN" in side().upper() and page.locator("#sidebody pre").count() > 0
                take("an engine stage box")
                shot("engine-stage", "2b-engine-stage.png")
            ok9s = all(v["cases_drawn"] > 0 and v["test_question_sheet"] and v["engine"] for v in summ.values())
            cond.append(("P9 the engine fills every stage box from the published traces; summary-only runs say so", bool(published) and set(found) == published and ok9b and ok9s,
                         f"{json.dumps(d9)}; stage sheet {ok9b}"))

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

            # P13, the phone: one column, the sheet below the view
            mp = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
            mp.on("pageerror", lambda e: errors.append(str(e)))
            mp.goto(url, wait_until="load")
            mp.wait_for_function("window.__explorer && window.__explorer.ready", timeout=60000, polling=250)
            for v in TABS:
                mp.locator(f"#tabs button[data-view='{v}']").click(); mp.wait_for_timeout(500)
                if v == "engine":
                    mp.wait_for_function("(() => { const e = window.__explorer.engine(); return e && e.task; })()", timeout=120000, polling=250)
                    mp.wait_for_timeout(600)
                vb, sb = mp.locator("#view").bounding_box(), mp.locator("#side").bounding_box()
                phone[v] = {"view_width": round(vb["width"]), "sheet_below": sb["y"] >= vb["y"] + vb["height"] - 1, "overflow_x": mp.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1")}
                mp.screenshot(path=os.path.join(a.shots, f"m-{v}.png"), full_page=True)
            mp.locator("#tabs button[data-view='engine']").click(); mp.wait_for_timeout(400)
            mp.locator("#view [data-key=fidelity]").click(); mp.wait_for_timeout(1200)
            mp.screenshot(path=os.path.join(a.shots, "m-engine-stage.png"), full_page=True)
            mp.close()
            browser.close()
    finally:
        srv.terminate()
        srv.wait()
    console_errors = [t for k, t in consoles if k == "error"]
    cond.append(("P1 no console error, page error or failed request", not errors and not console_errors and not failed and not page_errors,
                 f"errors {errors[:3]} console {console_errors[:3]} failed {failed[:3]} page {page_errors[:3]}"))
    cond.append(("P5 published data is what may be published", not audit, f"audit {audit[:5]}"))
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
    ph = {v: x for v, x in phone.items() if not (x["view_width"] >= 360 and x["sheet_below"] and not x["overflow_x"])}
    cond.append(("P13 first screens: nothing clipped, an empty sheet, words under the limits; one column on a phone",
                 set(first) == set(TABS) and set(phone) == set(TABS) and not over and not clip and not sheet and not ph,
                 f"over {over}; clipped {clip}; sheet {sheet}; phone {ph}"))
    print(f"\nGPU: {gpu}")
    print("first screen words (limit): " + ", ".join(f"{v} {first[v]['words']} ({WORD_LIMIT[v]})" for v in TABS if v in first))
    print("phone: " + json.dumps(phone))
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
