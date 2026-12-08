// The measured result of FOLD-2, drawn with holon-draw. One place in a story at the centre; every other place around
// it. A spoke is how much the two share of the state; its colour is what the stories say; the disc at its end is what
// swapping that place's value costs the reader at the centre. The numbers are the stake's (workbench/fold2.json).

const KIND = { held: "the stories decide them together", independent: "the stories decide them apart", undeclared: "the stories do not say" };
const pc = (v) => (v == null ? "–" : `${Math.round(v * 100)}%`);
const words = (s) => { const w = [...new Set(s.pairs.flatMap((p) => p.split("/")))]; return w.length > 4 ? `${w.slice(0, 4).join(", ")}…` : w.join(", "); };

export function renderFold(box, data, { el, cssVar, createStage }) {
  const M = data.matrix, n = M.scenarios.length;
  const S = { h: Math.max(0, M.scenarios.findIndex((s) => s.name.startsWith("he_it_she"))), patch: "none" };
  const fonts = [{ px: 11, weight: "", family: "ui-sans-serif, system-ui, sans-serif" }, { px: 11, weight: "bold ", family: "ui-sans-serif, system-ui, sans-serif" }];
  const colours = () => ({ bg: cssVar("--card"), fg: cssVar("--fg"), muted: cssVar("--muted"), rule: cssVar("--rule"), x: cssVar("--x"), y: cssVar("--y") });
  const rgb = (hex) => { const v = parseInt(hex.replace("#", ""), 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; };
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
  const scenChips = chips(M.scenarios.map((s, i) => [i, words(s)]), () => S.h, (v) => { S.h = v; });
  const c1 = el("canvas", { height: "10", "data-b": "GraphView", "aria-label": "One place in a story and every other place around it" });
  const say1 = el("p", { class: "goes", style: "font-size:.92rem;color:var(--fg);margin:.7rem 0 0" });
  const c2 = el("canvas", { height: "10", "data-b": "GraphView", "aria-label": "The price of each patch beside random turns of it" });
  const say2 = el("p", { class: "goes", style: "font-size:.92rem;color:var(--fg);margin:.7rem 0 0" });
  const c3 = el("canvas", { height: "10", "data-b": "GraphView", "aria-label": "A direction from an earlier step kept alone at step 12" });
  const say3 = el("p", { class: "goes", style: "font-size:.92rem;color:var(--fg);margin:.7rem 0 0" });
  const c4 = el("canvas", { height: "10", "data-b": "GraphView", "aria-label": "Swapping only another place's value: how much of what the text predicts the model does" });
  const say4 = el("p", { class: "goes", style: "font-size:.92rem;color:var(--fg);margin:.7rem 0 0" });
  let st1 = null, st2 = null, st3 = null, st4 = null;

  function draw1() {
    const C = colours(), W = size(c1, 0), Hh = Math.min(560, Math.max(380, W * 0.74)); size(c1, Hh);
    st1 = st1 || stageFor(c1, C);
    const cx = W / 2, cy = Hh / 2, Rr = Math.min(W / 2 - 120, Hh / 2 - 84), h = S.h;
    const order = ["held", "undeclared", "independent"];
    const others = [...Array(n).keys()].filter((g) => g !== h).sort((a, b) => order.indexOf(M.kind[h][a]) - order.indexOf(M.kind[h][b]) || M.overlap[h][b] - M.overlap[h][a]);
    const col = { held: C.x, independent: C.y, undeclared: C.muted };
    st1.setDpr(window.devicePixelRatio || 1); st1.begin();
    st1.strokeCircle(cx, cy, Rr, 1, C.rule);
    const labels = [];
    others.forEach((g, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * (i + 0.5)) / others.length, x = cx + Rr * Math.cos(a), y = cy + Rr * Math.sin(a);
      const k = M.kind[h][g], w = 0.6 + 7 * M.overlap[h][g];
      st1.path([[cx, cy], [x, y]], w, col[k], k === "undeclared" ? [3, 4] : null);
      const harm = Math.max(0, M.swap_harm[h][g] ?? 0), r = 2.5 + 26 * Math.sqrt(harm);
      st1.disc(x, y, r, col[k]);
      if (M.above_chance[h][g]) st1.strokeCircle(x, y, r + 3, 1.5, C.fg);
      labels.push({ t: words(M.scenarios[g]).split(", ").slice(0, 2).join(", "), side: Math.cos(a) >= 0 ? 1 : -1, y: cy + (Rr + 14 + r) * Math.sin(a), out: Rr + 14 + r });
    });
    // labels in two columns, kept one line apart, each as near its disc as the others allow
    for (const side of [1, -1]) {
      const L = labels.filter((l) => l.side === side).sort((p, q) => p.y - q.y), gap = 14, m = L.length;
      const mid = L.findIndex((l) => l.y >= cy), from = mid < 0 ? m : mid;
      for (let i = from - 2; i >= 0; i--) L[i].y = Math.min(L[i].y, L[i + 1].y - gap);
      for (let i = from + 1; i < m; i++) L[i].y = Math.max(L[i].y, L[i - 1].y + gap);
      for (const l of L) {
        const dy = l.y - cy, lx = cx + side * (Math.sqrt(Math.max(0, l.out * l.out - dy * dy)) + 4);
        st1.text(l.t, 0, lx, l.y, C.muted, side > 0 ? "left" : "right", "middle");
      }
    }
    st1.disc(cx, cy, 9, C.fg);
    st1.end(c1.width, c1.height);
    const s = M.scenarios[h], cnt = (k) => others.filter((g) => M.kind[h][g] === k).length;
    const worst = others.filter((g) => M.kind[h][g] === "independent").sort((a, b) => (M.swap_harm[h][b] ?? 0) - (M.swap_harm[h][a] ?? 0))[0];
    const di = s.drop.independent, dh = s.drop.held;
    say1.textContent = `Read it like this: the centre is the place where ${words(s)} comes next. Of the ${others.length} other places, the stories decide ${cnt("held")} together with it and ${cnt("independent")} apart from it. ` +
      (di.left != null ? `With everything they decide apart dropped, ${pc(di.left)} of the choice is left (spans of the same size drawn like the state itself leave ${pc(di.control)}). ` : "") +
      (dh.left != null ? `With everything they decide together dropped, ${pc(dh.left)} is left (same-size spans: ${pc(dh.control)}). ` : "") +
      (worst != null ? `Among the places decided apart, putting in the answer of ${words(M.scenarios[worst])} costs most: ${(M.swap_harm[h][worst] ?? 0).toFixed(3)} added loss, beside ${(M.control_swap_harm[h][worst] ?? 0).toFixed(3)} for a span of the same size.` : "");
  }

  function draw2() {
    const C = colours(), W = size(c2, 160), P = data.patch;
    st2 = st2 || stageFor(c2, C);
    const rows = [["sparse", "only the places that overlap above chance"], ["exact", "every pair the stories decide apart"], ["first", "the same, first-order form"]];
    const L = 12, Rg = 70, top = 26, rh = 40;
    const max = Math.max(...rows.flatMap(([k]) => [P[k]["1.0"].price, ...P[k].turned_prices]), 1e-6), X = (v) => L + (W - L - Rg) * Math.max(0, v) / max;
    st2.setDpr(window.devicePixelRatio || 1); st2.begin();
    st2.text("added loss per byte, with the patch at every position", 0, L, 9, C.muted, "left", "middle");
    rows.forEach(([k, label], i) => {
      const y = top + i * rh + 22, p = P[k]["1.0"].price;
      st2.text(label, 0, L, y - 14, C.fg, "left", "middle");
      st2.line(L, y, W - Rg, y, 1, C.rule);
      P[k].turned_prices.forEach((t) => st2.disc(X(t), y, 4, C.muted));
      st2.disc(X(p), y, 6, C.x);
      st2.text(p.toFixed(3), 1, Math.min(X(p) + 10, W - Rg + 6), y - 14, C.fg, "left", "middle");
    });
    st2.end(c2.width, c2.height);
    const sp = P.sparse, ex = P.exact;
    say2.textContent = `Read it like this: a patch is one linear map put in after step 12 so that places the stories decide apart can no longer read each other. The orange dot is its price; the grey dots are the same map turned at random, five times. ` +
      `The model's loss with no patch is ${P.base_loss.toFixed(3)} per byte. The patch for every such pair costs ${ex["1.0"].price.toFixed(3)}; at a quarter strength ${ex["0.25"].price.toFixed(3)}. ` +
      `The patch for only the ${P.sparse_blocks.length} pairs of places that overlap above chance costs ${sp["1.0"].price.toFixed(3)}.`;
  }

  function draw3() {
    const C = colours(), W = size(c3, 190), T = data.turn, steps = Object.keys(T);
    st3 = st3 || stageFor(c3, C);
    const L = 44, Rg = 10, top = 14, bot = 34, H = 190 - top - bot, cw = (W - L - Rg) / steps.length;
    const lo = -0.1, hi = 1.1, Y = (v) => top + H * (1 - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo));
    st3.setDpr(window.devicePixelRatio || 1); st3.begin();
    for (const g of [0, 0.5, 1]) { st3.line(L, Y(g), W - Rg, Y(g), 1, C.rule); st3.text(pc(g), 0, L - 8, Y(g), C.muted, "right", "middle"); }
    steps.forEach((s, i) => {
      const x0 = L + i * cw + cw * 0.2, bw = cw * 0.18, t = T[s];
      [["plain_median", C.y], ["turned_median", C.x], ["shuffled_median", C.muted]].forEach(([k, colr], j) => {
        const y = Y(t[k]); st3.rect(x0 + j * (bw + 4), Math.min(y, Y(0)), bw, Math.max(2, Math.abs(Y(0) - y)), colr, 3);
      });
      st3.text(`from step ${s}`, 0, L + (i + 0.5) * cw, top + H + 14, C.muted, "center", "middle");
    });
    st3.end(c3.width, c3.height);
    const t = T[steps[steps.length - 1]], f = T[steps[0]];
    say3.textContent = `Read it like this: a reader's direction is taken at an earlier step and kept alone at step 12. Copied as it is, from step ${steps[steps.length - 1]} it carries ${pc(t.plain_median)} of the choice; through one rotation fitted between the two steps on other places' sentences, ${pc(t.turned_median)}; through a rotation fitted on shuffled pairs, ${pc(t.shuffled_median)}. ` +
      `From step ${steps[0]}: ${pc(f.plain_median)}, ${pc(f.turned_median)}, ${pc(f.shuffled_median)}.`;
  }

  function draw4() {
    const B = data.b;
    if (!B) return;
    const C = colours(), W = size(c4, 190);
    st4 = st4 || stageFor(c4, C);
    const rows = [["q", "its own answer span", C.y], ["m", "where its word is remembered", C.x], ["drawn", "a random span", C.muted]];
    const L = 44, Rg = 10, top = 18, bot = 46, H = 190 - top - bot, cw = (W - L - Rg) / rows.length, hi = 0.3;
    const Y = (v) => top + H * (1 - Math.max(0, Math.min(hi, v)) / hi);
    st4.setDpr(window.devicePixelRatio || 1); st4.begin();
    for (const g of [0, 0.1, 0.2, 0.3]) { st4.line(L, Y(g), W - Rg, Y(g), 1, C.rule); st4.text(pc(g), 0, L - 8, Y(g), C.muted, "right", "middle"); }
    rows.forEach(([k, name, colr], i) => {
      const v = B.slope[k], bw = Math.min(70, cw * 0.4), xm = L + (i + 0.5) * cw;
      st4.rect(xm - bw / 2, Y(v), bw, Math.max(2, Y(0) - Y(v)), colr, 3);
      st4.text(pc(v), 1, xm, Y(v) - 9, C.fg, "center", "middle");
      st4.text(name, 0, xm, top + H + 14, C.muted, "center", "middle");
      st4.text(`with the text: ${pc(B.sign[k])}`, 0, xm, top + H + 30, C.muted, "center", "middle");
    });
    st4.end(c4.width, c4.height);
    say4.textContent = `Read it like this: the discs above put another place's answer into the state from where it was being given. Here only its value is swapped: the last of its words in the 128 letters the model sees, taken from another sentence at the same kind of place. ` +
      `That costs a median ${B.value_q.toFixed(3)} added loss, against ${B.presence.toFixed(3)} for the first swap. Each bar is how much of the move the text predicts the model makes, over the ${B.held_cells} pairs of places the text ties together. ` +
      `Through the other place's own answer span it makes ${pc(B.slope.q)} of it; through directions fitted where the word is remembered, ${pc(B.slope.m)}. Under each bar: how often the move has the direction the text gives; half would be chance.`;
  }

  function draw() { scenChips.sync(); draw1(); draw2(); draw3(); draw4(); }
  const label = (t) => el("div", { class: "goes", style: "margin:.2rem 0 .3rem" }, t);
  const key = (c, t, extra = "") => el("span", {}, el("i", { style: `background:${c};${extra}` }), t);
  box.append(
    el("div", { class: "card", "data-b": "CardShell" }, label("A place in a story: one of these words comes next"), scenChips, c1,
      el("div", { class: "legend" }, key("var(--x)", KIND.held), key("var(--y)", KIND.independent), key("var(--muted)", KIND.undeclared, "opacity:.6"),
        el("span", {}, "thicker spoke: more of the state shared"), el("span", {}, "bigger disc: putting its answer into the state costs the centre more"), el("span", {}, "ring: shared above chance")), say1),
    el("div", { class: "card", "data-b": "CardShell" }, c2, say2),
    el("div", { class: "card", "data-b": "CardShell" }, c3,
      el("div", { class: "legend" }, key("var(--y)", "copied as it is"), key("var(--x)", "through the fitted rotation"), key("var(--muted)", "rotation fitted on shuffled pairs", "opacity:.6")), say3));
  if (data.b) box.append(el("div", { class: "card", "data-b": "CardShell" }, label("Swapping only the value: how much of what the text predicts the model does"), c4, say4));
  window.addEventListener("resize", draw);
  draw();
  return { S, draw };
}
