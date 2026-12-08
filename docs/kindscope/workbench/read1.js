// The measured result of READ-1, drawn with holon-draw. Two pictures: one direction kept alone or taken away, step by
// step; and a state moved from one step to another. The numbers are the stake's (workbench/read1.json), not computed
// in the page.

const DOSES = [["0.75", "a quarter"], ["0.5", "half"], ["0.25", "three quarters"], ["0.1", "nine tenths"], ["0.0", "all"]];
const RANKS = [["1", "one direction"], ["4", "four"], ["16", "sixteen"]];
const MAPS = [["identity", "as it is"], ["shift", "re-centred"], ["turn", "one rotation"], ["linear", "any linear map"], ["random", "a random rotation"]];
const STEP = (s) => `${s % 2 ? "look back" : "rewrite"} ${Math.ceil(s / 2)}`;
const pc = (v) => `${Math.round(v * 100)}%`;

export function renderRead1(box, data, { el, cssVar, createStage }) {
  const S = { c: 0, rank: "1", dose: "0.0", map: "turn" };
  const fonts = [{ px: 11, weight: "", family: "ui-sans-serif, system-ui, sans-serif" }, { px: 11, weight: "bold ", family: "ui-sans-serif, system-ui, sans-serif" }];
  const colours = () => ({ bg: cssVar("--card"), fg: cssVar("--fg"), muted: cssVar("--muted"), rule: cssVar("--rule"), x: cssVar("--x"), y: cssVar("--y") });
  const rgb = (hex) => { const n = parseInt(hex.replace("#", ""), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  const mix = (a, b, t) => { const x = rgb(a), y = rgb(b); return `rgba(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")},1)`; };
  const stageFor = (canvas, C) => { const c0 = rgb(C.bg); return createStage(canvas, { dpr: window.devicePixelRatio || 1, clear: [c0[0] / 255, c0[1] / 255, c0[2] / 255, 1], styles: fonts }); };
  const size = (canvas, cssH) => {
    const dpr = window.devicePixelRatio || 1, cssW = canvas.parentElement.clientWidth - 36;
    canvas.style.height = cssH + "px"; canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssH * dpr);
    return cssW;
  };
  const chips = (items, get, set) => {
    const row = el("div", { class: "chips", "data-b": "Choice" });
    items.forEach(([id, label]) => row.append(el("button", { "aria-pressed": String(get() === id), onclick: () => { set(id); draw(); } }, label)));
    row.sync = () => [...row.children].forEach((b, i) => b.setAttribute("aria-pressed", String(get() === items[i][0])));
    return row;
  };

  // ---- picture 1: kept alone, taken away
  const pairChips = chips(data.contrasts.map((c, i) => [i, c.name.replace(" ", " / ")]), () => S.c, (v) => { S.c = v; });
  const rankChips = chips(RANKS, () => S.rank, (v) => { S.rank = v; });
  const doseChips = chips(DOSES, () => S.dose, (v) => { S.dose = v; });
  const c1 = el("canvas", { height: "10", "data-b": "GraphView", "aria-label": "Share of the choice that survives, step by step" });
  const say1 = el("p", { class: "goes", style: "font-size:.92rem;color:var(--fg);margin:.7rem 0 0" });
  const c2 = el("canvas", { height: "10", "data-b": "GraphView", "aria-label": "How often a swapped state gives the other sentence's answer, from one step to another" });
  const mapChips = chips(MAPS, () => S.map, (v) => { S.map = v; });
  const say2 = el("p", { class: "goes", style: "font-size:.92rem;color:var(--fg);margin:.7rem 0 0" });
  let st1 = null, st2 = null;

  function draw1() {
    const C = colours(), c = data.contrasts[S.c], W = size(c1, 230);
    st1 = st1 || stageFor(c1, C);
    const L = 44, Rr = 10, top = 14, bot = 34, H = 230 - top - bot, n = 12, cw = (W - L - Rr) / n;
    const lo = -0.25, hi = 1.8, Y = (v) => top + H * (1 - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo));
    const kept = c.cells.C[S.rank][S.dose], gone = c.cells.C[S.rank].remove;
    st1.setDpr(window.devicePixelRatio || 1); st1.begin();
    for (const g of [0, 0.5, 1]) {
      st1.line(L, Y(g), W - Rr, Y(g), 1, C.rule);
      st1.text(pc(g), 5, L - 8, Y(g), C.muted, "right", "middle");
    }
    for (let i = 0; i < n; i++) {
      const cx = L + (i + 0.5) * cw, s = i + 1;
      if (c.site === s) {
        st1.rect(cx - cw / 2 + 1, top, cw - 2, H, mix(C.bg, C.rule, 0.45), 4);
        st1.text("first needed", 5, cx, top + H + 27, C.muted, "center", "middle");
      }
      st1.rect(cx - cw * 0.3, Y(kept[i][3]), cw * 0.6, Math.max(2, Y(kept[i][2]) - Y(kept[i][3])), mix(C.bg, C.muted, 0.35), 3);
      st1.text(String(s + 1), 5, cx, top + H + 12, C.muted, "center", "middle");
    }
    const pts = (rows) => rows.map((r, i) => [L + (i + 0.5) * cw, Y(r[0])]);
    st1.path(pts(gone), 2, C.y); st1.path(pts(kept), 2, C.x);
    pts(gone).forEach(([x, y]) => st1.disc(x, y, 3.5, C.y));
    pts(kept).forEach(([x, y]) => st1.disc(x, y, 3.5, C.x));
    st1.text("step", 5, L - 8, top + H + 12, C.muted, "right", "middle");
    st1.text("share of the choice that survives", 5, L, top + H + 27, C.muted, "left", "middle");
    st1.end(c1.width, c1.height);
    const [x, y] = c.name.split(" ");
    if (c.site) {
      const i = c.site - 1, k = kept[i], g = gone[i];
      say1.textContent = `Read it like this: for “${x}” against “${y}”, step ${c.site + 1} (${STEP(c.site)}) is the first where taking the direction away breaks the choice (${pc(g[0])} is left). ` +
        `Kept there with ${DOSES.find((d) => d[0] === S.dose)[1]} of the rest dropped, it carries ${pc(k[0])}. Other directions of the same size carry between ${pc(k[2])} and ${pc(k[3])}.`;
    } else say1.textContent = `For “${x}” against “${y}” no step was found where taking one direction away breaks the choice.`;
  }

  function draw2() {
    const C = colours(), W = size(c2, 0), n = 12, L = 44, top = 30;
    const cw = Math.max(14, Math.min(30, (W - L - 10) / n)), Hh = top + n * cw + 8;
    size(c2, Hh);
    st2 = st2 || stageFor(c2, C);
    const M = data.swap[S.map], zero = mix(C.bg, C.rule, 0.5);
    const zhex = "#" + zero.replace("rgba(", "").replace(",1)", "").split(",").map((v) => Number(v).toString(16).padStart(2, "0")).join("");
    st2.setDpr(window.devicePixelRatio || 1); st2.begin();
    st2.text("down: taken after step.  across: put in after step", 5, L, 9, C.muted, "left", "middle");
    for (let b = 0; b < n; b++) st2.text(String(b + 2), 5, L + (b + 0.5) * cw, top - 9, C.muted, "center", "middle");
    for (let a = 0; a < n; a++) {
      st2.text(String(a + 2), 5, L - 6, top + (a + 0.5) * cw, C.muted, "right", "middle");
      for (let b = 0; b < n; b++) {
        const v = ((a === b ? data.swap.same[a] : M[a][b]) - 0.5) * 2; // 0 is a coin flip
        const col = v >= 0 ? mix(zhex, C.x, Math.min(1, v)) : mix(zhex, C.y, Math.min(1, -v));
        st2.rect(L + b * cw + 1, top + a * cw + 1, cw - 2, cw - 2, col, 3);
        if (a === b) st2.strokeRoundRect(L + b * cw + 1, top + a * cw + 1, cw - 2, cw - 2, 3, 1, C.muted);
      }
    }
    st2.end(c2.width, c2.height);
    const med = (xs) => { const s = [...xs].sort((p, q) => p - q); return s.length ? (s[(s.length - 1) >> 1] + s[s.length >> 1]) / 2 : 0; };
    const cells = (f) => { const o = []; for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) if (a !== b && f(a, b)) o.push(M[a][b]); return o; };
    const early = med(cells((a, b) => b < 8)), fwd = med(cells((a, b) => a >= 8 && b > a)), back = med(cells((a, b) => b >= 8 && a > b));
    say2.textContent = `Read it like this: a cell is one swap. The state of a sentence that goes on the other way is taken after one step and put into this sentence after another, ${MAPS.find((m) => m[0] === S.map)[1]}. ` +
      `The colour is how often the sentence then gives the other sentence's answer; a coin flip is 50% and has no colour. Put in before step 10, it does so ${pc(early)} of the time: the choice is not at this position yet. ` +
      `Among the last four steps, carried forward ${pc(fwd)}, carried backward ${pc(back)}. The outlined diagonal is the same step on both sides. This picture was read after the staked lines were scored and is not one of them.`;
  }

  function draw() { [pairChips, rankChips, doseChips, mapChips].forEach((r) => r.sync()); draw1(); draw2(); }

  const label = (t) => el("div", { class: "goes", style: "margin:.2rem 0 .3rem" }, t);
  box.append(
    el("div", { class: "card", "data-b": "CardShell" }, label("Two words the model chooses between"), pairChips, label("Keep"), rankChips, label("and drop this much of the rest"), doseChips, c1,
      el("div", { class: "legend" }, el("span", {}, el("i", { style: "background:var(--x)" }), "kept, the rest dropped"), el("span", {}, el("i", { style: "background:var(--y)" }), "taken away, the rest kept"),
        el("span", {}, el("i", { style: "background:var(--muted);opacity:.45" }), "other directions, kept the same way")), say1),
    el("div", { class: "card", "data-b": "CardShell" }, mapChips, c2,
      el("div", { class: "legend" }, el("span", {}, el("i", { style: "background:var(--x)" }), "gives the other sentence's answer"), el("span", {}, el("i", { style: "background:var(--y)" }), "keeps its own")), say2));
  window.addEventListener("resize", draw);
  draw();
  return { S, draw };
}
