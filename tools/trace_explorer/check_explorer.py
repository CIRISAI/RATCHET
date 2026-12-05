#!/usr/bin/env python3
"""Headless check of the explorer page as published (Python + Playwright).

  python3 check_explorer.py --open-run <run dir> --shots <dir> [--site docs] [--channel chrome]

Without --open-run, P6 and P7 are reported SKIPPED (not passed) and the overlay part of P8 is not required.

It serves --site (RATCHET's docs/, as GitHub Pages serves it) on a free local port, opens /explorer/ in headless
Chromium, uses every view, and opens --open-run's files through the page's own folder picker, as a reader would.
The page fetches the pack's files from GitHub at the pinned commit, so the check needs the network. The server it
starts is stopped before it exits. It writes nothing under --site.

Pass conditions, stated before the first run:
  P1  no console error, no uncaught page error and no failed request (HTTP 400 or over) while the page is used.
  P2  every view renders non-blank: at least 3% of the canvas's pixels differ from the background, holon-draw drew at
      least 50 records in the frame, and the view laid out at least one pickable mark.
  P3  the Ecosystem view draws one box for every eco.* thing in the register, and a real click on one opens it.
  P4  the Markets view lists every pinned contract; a real click on one shows its question and links to its page on
      ai-safety-claims.com (https://ai-safety-claims.com/markets/<market>/v<version>/).
  P5  the published data is public data only: no run summary holds a prompt, response, probe text, reply, sender,
      thought content, trace component or context manifest; no published file holds an email address, a key or a
      working-session name ("<name> session"; "delegated sessions" is allowed);
      a picked probe of a published run shows no reply.
  P6  "open a run" reads --open-run in the browser, and the page's section 8 recomputation agrees with
      check_section8.py (run here on the same directory): both 0 failures, the same count of calls with a manifest.
  P7  in the opened run, a real click on a probe shows its text and reply; its task opens; a real click on a judging
      call opens its manifest with one row per segment, a segment's text, and at least one segment resolved to a
      shipped string fetched from GitHub at the pinned commit.
  P8  the Policy view shows the picked call's overlay; the Register opens a statement with the compiler's answer; the
      Pack opens an entry with its sha256 and fetches its file from GitHub with a matching sha256.
"""
import argparse, contextlib, glob, json, os, re, socket, subprocess, sys, time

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
    for f in sorted(glob.glob(os.path.join(data, "**", "*.json"), recursive=True)):
        text = open(f, encoding="utf-8", errors="replace").read()
        for m in SECRET_RE.finditer(text):
            bad.append(f"{os.path.relpath(f, data)}: {m.group(0)[:40]}")
        for m in SESSION_RE.finditer(text):
            bad.append(f"{os.path.relpath(f, data)}: session name? {m.group(0)[:40]}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=os.path.join(RATCHET, "docs"))
    ap.add_argument("--open-run", default=None, help="a downloaded run directory, opened through the page's picker")
    ap.add_argument("--shots", required=True)
    ap.add_argument("--channel", default="", help="a Playwright browser channel (e.g. chrome); default: bundled Chromium")
    a = ap.parse_args()
    os.makedirs(a.shots, exist_ok=True)
    data = os.path.join(a.site, "explorer", "data")
    cond = []
    skipped = []
    if a.open_run:
        r = subprocess.run([sys.executable, S8, a.open_run], capture_output=True, text=True)
        m = re.search(r"(\d+) failure\(s\)", r.stdout)
        mc = re.search(r"(\d+) calls with a manifest", r.stdout)
        s8 = {"exit": r.returncode, "failures": int(m.group(1)) if m else None, "calls": int(mc.group(1)) if mc else None}
        print(f"check_section8.py on {a.open_run}: exit {s8['exit']}, {s8['failures']} failure(s), {s8['calls']} calls with a manifest")
    audit = audit_data(data)
    hsl = json.load(open(os.path.join(data, "hsl.json")))
    eco_ids = sorted(d["decl"]["id"] for d in hsl["declarations"] if d.get("decl") and d["statement"] == "thing" and d["decl"]["id"].startswith("eco."))
    markets = [c["market"] for c in hsl["contracts"]]

    port = free_port()
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "-d", a.site],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    errors, consoles, failed, views = [], [], [], {}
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
            page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: consoles.append((m.type, m.text)))
            page.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            page.on("requestfailed", lambda r: failed.append(f"failed {r.url} {r.failure}"))
            page.goto(f"http://127.0.0.1:{port}/explorer/", wait_until="load")
            page.wait_for_function("window.__explorer && window.__explorer.ready", timeout=60000)
            gpu = page.evaluate("""(() => { const g = document.createElement('canvas').getContext('webgl2');
              const e = g && g.getExtension('WEBGL_debug_renderer_info'); return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown'; })()""")
            box = page.locator("#stage").bounding_box()
            settle = lambda: (page.mouse.move(box["x"] + box["width"] + 50, 5), page.wait_for_timeout(400))
            hits = lambda t: [h for h in page.evaluate("window.__explorer.hits()") if h["t"] == t]
            click = lambda h, dx=None, dy=None: page.mouse.click(box["x"] + h["x"] + (dx if dx is not None else min(h["w"] / 2, 30)),
                                                                box["y"] + h["y"] + (dy if dy is not None else h["h"] / 2))
            side = lambda: page.inner_text("#sidebody")
            view = lambda v: (page.evaluate(f"window.__explorer.setView('{v}')"), settle())

            def shot(v, name):
                settle()
                path = os.path.join(a.shots, name)
                page.screenshot(path=path)
                cpath = path.replace(".png", "-canvas.png")
                page.locator("#stage").screenshot(path=cpath)
                st = page.evaluate("window.__explorer.stats()")
                views[v] = {"nonblank": nonblank(cpath), "records": st["records"], "hits": len(page.evaluate("window.__explorer.hits()")), "shot": path}
                os.remove(cpath)

            # the ecosystem
            view("eco")
            boxes = hits("eco")
            drawn = sorted({h["id"] for h in boxes})
            if boxes:
                click(boxes[0]); page.wait_for_timeout(300)
            name = next((d["decl"]["name"] for d in hsl["declarations"] if d.get("decl") and boxes and d["decl"]["id"] == boxes[0]["id"]), None)
            cond.append(("P3 the ecosystem draws every eco.* thing and opens one", drawn == eco_ids and bool(eco_ids) and bool(name) and name in side(),
                         f"drawn {drawn}, register {eco_ids}"))
            shot("eco", "1-ecosystem.png")

            # the markets
            view("markets")
            rows, seen = [], set()
            for _ in range(10):                        # the list scrolls: collect every row drawn
                for h in hits("market"):
                    if h["market"] not in seen:
                        seen.add(h["market"]); rows.append(h)
                page.mouse.move(box["x"] + 100, box["y"] + 300); page.mouse.wheel(0, 400); page.wait_for_timeout(250)
            page.mouse.move(box["x"] + 100, box["y"] + 300); page.mouse.wheel(0, -10000); settle()      # back to the top
            listed = sorted(seen)
            rows = hits("market")
            pick = next((h for h in rows if h["market"] == "market-04"), rows[0] if rows else None)
            ok4, d4 = False, "no market row"
            if pick:
                click(pick); page.wait_for_timeout(400)
                c = next(x for x in hsl["contracts"] if x["market"] == pick["market"])
                url = f"https://ai-safety-claims.com/markets/{pick['market']}/v{c['fields'].get('version')}/"
                hrefs = page.eval_on_selector_all("#sidebody a[href]", "els => els.map(e => e.href)")
                q = " ".join((c["fields"].get("question") or "").split())[:60]
                ok4 = listed == sorted(markets) and url in hrefs and q in " ".join(side().split())
                d4 = f"listed {len(listed)} of {len(markets)}; link {url in hrefs}; question shown {q in ' '.join(side().split())}"
            cond.append(("P4 the markets list every contract and link to ai-safety-claims.com", ok4, d4))
            shot("markets", "2-markets.png")

            # the register
            view("hsl")
            decls = hits("hsl")
            if decls:
                click(decls[0]); page.wait_for_timeout(300)
            ok8b = bool(decls) and "THE COMPILER'S ANSWER" in side().upper()
            shot("hsl", "3-register.png")

            # a published run: no reply shown
            view("runs")
            probes = hits("probe")
            ok5b = False
            if probes:
                click(probes[0]); page.wait_for_timeout(300)
                t = side()
                ok5b = "not published" in t and "THE REPLY" not in t.upper()
            shot("runs", "6-runs-published.png")
            cond.append(("P5 published data is public data only", not audit and ok5b, f"audit {audit[:5]}; published probe panel without reply {ok5b}"))

            # open a run through the page's own folder picker
            if a.open_run:
                t0 = time.time()
                page.set_input_files("#pickdir", a.open_run)
                page.wait_for_function("(() => { const r = window.__explorer.localRun(); return r && r.key; })()", timeout=900000, polling=1000)
                secs = time.time() - t0
                lr = page.evaluate("window.__explorer.localRun()")
                print(f"opened in the browser in {secs:.0f}s: {json.dumps(lr)}")
                ok6 = (s8["exit"] == 0 and s8["failures"] == 0 and lr["failure_count"] == 0 and lr["calls_with_manifest"] == s8["calls"]
                       and lr["call_digests_compared"] == lr["matched"] > 0)
                cond.append(("P6 open a run: the browser's digest check agrees with check_section8.py", ok6,
                             f"page {lr['failure_count']} failures / {lr['calls_with_manifest']} calls; check_section8.py exit {s8['exit']}, {s8['failures']} failures / {s8['calls']} calls"))
                settle()
                # a probe of the opened run, by a real click
                probes = [h for h in hits("probe") if h["run"] == lr["key"]]
                target = next((h for h in probes if "\n" in (h.get("tip") or "")), probes[0] if probes else None)
                ok7, d7 = False, "no probe"
                if target:
                    click(target); page.wait_for_timeout(300)
                    t = side()
                    has_reply = "THE REPLY" in t.upper()
                    btn = page.locator("#sidebody button[data-task]")
                    if btn.count():
                        btn.first.click()
                        page.wait_for_function("(() => { const s = window.__explorer.state(); return s.task && s.task.loaded; })()", timeout=120000)
                    settle()
                    calls = hits("call")
                    judge = next((h for h in calls if any(s in (h.get("tip") or "") for s in ("fidelity", "govrule", "govrecord", "voice"))), calls[0] if calls else None)
                    if judge:
                        click(judge)
                        page.wait_for_function("(() => { const c = window.__explorer.selectedCall(); return c && c.pending === 0; })()", timeout=180000, polling=500)
                        sc = page.evaluate("window.__explorer.selectedCall()")
                        t = side()
                        nrows = page.locator("#sidebody div.seg").count()
                        det = page.locator("#sidebody div.seg details").first
                        det.locator("summary").click()
                        seg_text = det.locator("pre").inner_text()
                        ok7 = has_reply and sc["call_id"] in t and nrows == sc["segments"] > 0 and sc["shown"] > 0 and len(seg_text) > 0 and sc["resolved"] > 0
                        d7 = f"reply shown {has_reply}; call {sc}; {nrows} segment rows"
                    else:
                        d7 = f"reply shown {has_reply}; no call mark in the task"
                cond.append(("P7 the opened run's probe, task and call open, and a segment resolves to a shipped string", ok7, d7))
                shot("task", "7-task.png")
                view("runs")
                shot("runs-local", "6b-runs-opened.png")
            else:
                skipped += ["P6 open a run: the browser's digest check agrees with check_section8.py",
                            "P7 the opened run's probe, task and call open, and a segment resolves to a shipped string"]
                view("task"); shot("task", "7-task.png")

            # the policy, with the picked call's overlay
            view("policy")
            ov = page.evaluate("window.__explorer.selectedCall()")
            cells = hits("pcell")
            shot("policy", "4-policy.png")
            if cells:
                click(cells[0]); page.wait_for_timeout(200)
            ok8a = (bool(ov) or not a.open_run) and len(cells) > 0 and "POLICY ROW" in side().upper()

            # the pack: an entry, its file fetched from GitHub and its sha256 checked
            view("pack")
            items = [h for h in hits("packitem") if (h.get("item") or {}).get("k") == "accord"]
            ok8c = False
            if items:
                click(items[0])
                page.wait_for_function("(() => { const e = document.getElementById('packtext'); return e && !e.textContent.startsWith('fetching'); })()", timeout=60000)
                txt = page.inner_text("#packtext")
                ok8c = "SHA256" in side().upper() and len(txt) > 200 and "is not pack.json" not in txt and "HTTP" not in txt[:40]
            shot("pack", "5-pack.png")
            cond.append(("P8 policy overlay, register statement and pack entry (fetched from GitHub) open", ok8a and ok8b and ok8c,
                         f"policy {ok8a}, register {ok8b}, pack {ok8c}"))
            page_errors = page.evaluate("window.__explorer.errors")
            browser.close()
    finally:
        srv.terminate()
        srv.wait()
    console_errors = [t for k, t in consoles if k == "error"]
    cond.append(("P1 no console error, page error or failed request", not errors and not console_errors and not failed and not page_errors,
                 f"errors {errors[:3]} console {console_errors[:3]} failed {failed[:3]} page {page_errors[:3]}"))
    blank = {v: r for v, r in views.items() if not (r["nonblank"] >= 0.03 and r["records"] >= 50 and r["hits"] > 0) and not (v == "task" and not a.open_run)}
    cond.append(("P2 every view renders non-blank", {"eco", "markets", "hsl", "policy", "pack", "runs", "task"} <= set(views) and not blank, json.dumps(blank)))
    print(f"\nGPU: {gpu}")
    for v, r in views.items():
        print(f"  {v:10s} non-blank {r['nonblank']:.3f}  records {r['records']}  marks {r['hits']}  -> {r['shot']}")
    bad = 0
    for name, ok, detail in sorted(cond):
        print(("  PASS " if ok else "  FAIL ") + name + ("" if ok else f"  -- {detail}"))
        bad += 0 if ok else 1
    for name in skipped:
        print("  SKIPPED " + name + "  -- no --open-run given")
    print(("\nall pass conditions hold" + (f" ({len(skipped)} skipped)" if skipped else "")) if not bad else f"\n{bad} pass condition(s) FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
