#!/usr/bin/env python3
"""Headless check of the Kindscope page: the model starts, every preset is answered, the trace finishes, a cell's
actions and the weight change run, and the page uses only its closed set of blocks. Software rendering; no GPU.
Usage: python3 check_page.py [--shots DIR]     (needs playwright with chromium)"""
import functools, http.server, os, sys, threading
from playwright.sync_api import sync_playwright
DOCS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "docs"))
BLOCKS = {"CardShell", "ItemRow", "FieldRow", "Chip", "Metric", "StateBlock", "Sheet", "Document", "Action", "Choice", "GraphView"}
shots = sys.argv[sys.argv.index("--shots") + 1] if "--shots" in sys.argv else None
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=DOCS)
handler.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
bad = []
# Software rendering only. "--use-gl=swiftshader" alone is no longer honoured: the browser then draws on the machine's
# graphics card. The renderer is checked before the page is opened.
SOFTWARE_GL = ["--use-angle=swiftshader", "--use-gl=angle", "--enable-unsafe-swiftshader", "--disable-gpu-compositing"]
RENDERER = """() => { const g = document.createElement('canvas').getContext('webgl2'); const e = g && g.getExtension('WEBGL_debug_renderer_info');
  return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'none'; }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=SOFTWARE_GL)
    pg = b.new_page(viewport={"width": 1000, "height": 1400})
    _r = pg.evaluate(RENDERER); assert "SwiftShader" in _r, f"not software rendering: {_r}"
    pg.on("pageerror", lambda e: bad.append("page error: " + str(e)[:300]))
    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/kindscope/")
    done = "globalThis.kindscope && globalThis.kindscope.R && (globalThis.kindscope.R.done.state === 1 || /almost the same|same number/.test(document.getElementById('grid-state').textContent))"
    pg.wait_for_function(done, timeout=180000)
    if "hash matches" not in pg.inner_text("#status"): bad.append("the model's hash was not checked")
    if "Read it like this" not in pg.inner_text("#grid-state"): bad.append("the first trace has no reading")
    box = pg.locator("#grid").bounding_box()
    pg.mouse.click(box["x"] + 96 + 3.5 * 24, box["y"] + 30 + 10.5 * 22)
    pg.wait_for_timeout(300)
    sheet = pg.inner_text("#sheet")
    for w in ("Copy it in", "Take it away", "Push", "Keep only one direction"):
        if w not in sheet: bad.append(f"the cell sheet lacks: {w}")
    pg.locator("#edit input[type=range]").evaluate("e => { e.value = 30; e.dispatchEvent(new Event('input')) }")
    pg.wait_for_timeout(300)
    if "The weights moved by" not in pg.inner_text("#edit"): bad.append("the weight change did not run")
    if shots: os.makedirs(shots, exist_ok=True); pg.screenshot(path=os.path.join(shots, "kindscope.png"), full_page=True)
    for pid in pg.eval_on_selector_all("#presets button", "bs => bs.map(b => b.dataset.id)"):
        pg.click(f"#presets button[data-id={pid}]")
        pg.wait_for_function(done, timeout=180000)
        out = pg.inner_text("#scenario-out").replace("\n", " ")
        print(f"{pid}: {out[:110]} | {pg.inner_text('#grid-state')[:90]}")
        if "%" not in out: bad.append(f"preset {pid}: no answer")
    used = set(pg.eval_on_selector_all("[data-b]", "es => es.map(e => e.dataset.b)"))
    if used - BLOCKS: bad.append(f"blocks outside the closed set: {sorted(used - BLOCKS)}")
    n = pg.locator("#record details").count()
    if n != 21: bad.append(f"the record lists {n} stakes, not 21")
    pg.wait_for_function("globalThis.kindscopeFold !== undefined", timeout=60000)
    says = pg.locator("#fold2 p.goes").all_inner_texts()
    if sum("Read it like this" in t for t in says) != 4: bad.append("the fold section does not read its four pictures")
    first = says[0] if says else ""
    pg.locator("#fold2 .chips button").nth(2).click(); pg.wait_for_timeout(300)
    if pg.locator("#fold2 p.goes").all_inner_texts()[0] == first: bad.append("picking another place does not change the fold picture's reading")
    if shots: pg.locator("#fold2").screenshot(path=os.path.join(shots, "fold.png"))
    if pg.locator("#method-box [data-b=ItemRow]").count() != 23: bad.append("the method section does not list its six steps, six guesses, five kinds of statement and six checks")
    if "67 statements for this page, 67 hold" not in pg.locator("#method-box").inner_text(): bad.append("the method section does not give the checker's answer")
    if "One stake as written" not in pg.locator("#method-box").inner_text(): bad.append("the method section does not show a stake as written")
    pg.locator("#method-box .seg button").nth(0).click(); pg.locator("#method-box .seg button").nth(2).click(); pg.wait_for_timeout(200)
    if pg.locator("#method-box .dot").count() != 2: bad.append("a guess does not show its outcome")
    if "You: 1 of 2 right" not in pg.locator("#method-box").inner_text(): bad.append("the method section does not keep the reader's score")
    if "49 held, 21 failed" not in pg.locator("#method-box").inner_text(): bad.append("the method section's tally is not the register's")
    if shots: pg.locator("#method-box").screenshot(path=os.path.join(shots, "method.png"))
    b.close()
srv.shutdown()
print("\n".join(bad) if bad else "page check: ok")
sys.exit(1 if bad else 0)
