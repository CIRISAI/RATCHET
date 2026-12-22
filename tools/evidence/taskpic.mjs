// Pictures an agent reads at the start of work: one task (--picture-task) and one lane (--picture-lane), drawn for a
// reading at about 1,500 px on the long side. Red, amber and green mean one thing only, the strength of evidence, and
// every one of them is doubled by a letter on the mark; everything else is blue, purple, grey or black, with border
// style and shape carrying standing, the critical chain and identifications. Self-contained SVG; PNG by headless Chrome.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fitWords } from "./brief.mjs";

// strength of evidence, the only use of these three hues; data-s marks every element that uses one
// P, replayed: a computation run again with byte-equal outputs, between proved (G) and amber (A)
export const RAG = { G: "#1b7a3a", P: "#1f6f8b", A: "#d98c00", R: "#c0392b" };
export const RAG_TINT = { G: "#d7eedd", P: "#d3e7ee", A: "#fbe9c6", R: "#f6d5d1" };
export const RAG_WORD = { G: "proved", P: "replayed, byte-equal outputs", A: "thin, amended or something against", R: "owed or nothing on record" };
export const INK = { black: "#111111", text: "#1d1d1d", soft: "#555555", rule: "#8a8a8a", faint: "#d4d4d4", panel: "#f4f4f6", blue: "#1f4e9c", blueFill: "#dce8f8", purple: "#5b3f8c", purpleFill: "#ece6f5", greyLeg: "#b8b8b8", greyLegFill: "#eeeeee" };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const chars = (w, font) => Math.floor(w / (font * 0.56));
// up to two lines of at most n characters, broken at a word; an overflow is cut at a word with "…"
const twoLines = (t, n) => { const w = String(t).split(" "); let a = ""; while (w.length && (a + " " + w[0]).trim().length <= n) a = (a + " " + w.shift()).trim(); if (!w.length) return [a]; let b = w.join(" "); if (b.length > n) b = fitWords(b, 1e9, n); return [a, b]; };
const wrapText = (t, n) => { const out = []; let cur = ""; for (const w of String(t).split(" ")) { if ((cur + " " + w).trim().length > n && cur) { out.push(cur); cur = w; } else cur = (cur + " " + w).trim(); } if (cur) out.push(cur); return out; };

// standing -> border: solid met, double part done, dashed planned or not started, dotted blocked
export function borderOf(standing) {
  const s = String(standing || "");
  if (/blocked/.test(s)) return { dash: "3 5", double: false, word: "blocked" };
  if (/part done/.test(s)) return { dash: "", double: true, word: "part done" };
  if (/planned|not started/.test(s)) return { dash: "10 6", double: false, word: /planned/.test(s) ? "planned, not run" : "not started" };
  if (/\bmet\b|done/.test(s)) return { dash: "", double: false, word: "met" };
  return { dash: "1 4", double: false, word: "not re-evaluated" };
}

function boxSvg(o, { x, y, w, h, id, title, standing, critical, fill = "#ffffff", font = 18, sub = 16, lines = 1 }) {
  const b = borderOf(standing);
  const sw = critical ? 4.5 : 2;
  o.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${INK.black}" stroke-width="${sw}"${b.dash ? ` stroke-dasharray="${b.dash}"` : ""}/>`);
  if (b.double) o.push(`<rect x="${x + 5}" y="${y + 5}" width="${w - 10}" height="${h - 10}" rx="4" fill="none" stroke="${INK.black}" stroke-width="1.5"/>`);
  o.push(`<text x="${x + 12}" y="${y + font + 8}" font-size="${font}" font-weight="bold" fill="${INK.text}">${esc(id)}</text>`);
  o.push(`<text x="${x + w - 10}" y="${y + font + 8}" font-size="${sub}" text-anchor="end" fill="${INK.soft}">${esc(b.word)}</text>`);
  if (lines === 1) o.push(`<text x="${x + 12}" y="${y + font + 8 + sub + 8}" font-size="${sub}" fill="${INK.text}">${esc(fitWords(title, 6, chars(w - 24, sub)))}</text>`);
  else {
    // up to six words over two lines
    const n = chars(w - 24, sub), all = fitWords(title, 6, 2 * n).split(" ");
    let l1 = ""; while (all.length && (l1 + " " + all[0]).trim().length <= n) l1 = (l1 + " " + all.shift()).trim();
    const l2 = fitWords(all.join(" "), 6, n);
    o.push(`<text x="${x + 12}" y="${y + font + 8 + sub + 8}" font-size="${sub}" fill="${INK.text}">${esc(l1)}</text>`);
    if (l2) o.push(`<text x="${x + 12}" y="${y + font + 8 + 2 * (sub + 6) + 2}" font-size="${sub}" fill="${INK.text}">${esc(l2)}</text>`);
  }
}

function badge(o, x, y, rag, identified) {
  const s = 34;
  if (rag === "grey") o.push(`<rect x="${x}" y="${y}" width="${s}" height="${s}" rx="5" fill="${INK.greyLegFill}" stroke="${INK.greyLeg}" stroke-width="2"/><text x="${x + s / 2}" y="${y + 24}" font-size="18" font-weight="bold" text-anchor="middle" fill="${INK.soft}">–</text>`);
  else o.push(`<rect data-s="${rag}" x="${x}" y="${y}" width="${s}" height="${s}" rx="5" fill="${RAG[rag]}"/><text x="${x + s / 2}" y="${y + 24}" font-size="19" font-weight="bold" text-anchor="middle" fill="#ffffff">${rag}</text>`);
  if (identified) o.push(`<rect x="${x + s + 6}" y="${y + 7}" width="30" height="20" rx="4" fill="#ffffff" stroke="${INK.purple}" stroke-width="2"/><text x="${x + s + 21}" y="${y + 22}" font-size="16" font-weight="bold" text-anchor="middle" fill="${INK.purple}">id</text>`);
}

function keySvg(o, x, y, w, drawn, extra = []) {
  const items = [
    ["rag", "G", "G green: proved, or proved and identified"],
    ["rag", "P", "P teal: replayed, outputs byte-equal"],
    ["rag", "A", "A amber: thin, amended, or against"],
    ["rag", "R", "R red: owed, or nothing on record"],
    ["grey", null, "– grey: identified, nothing proved"],
    ["id", null, "id: an identification (named reading)"],
    ["fill", null, "blue fill: this task"],
    ["border", "", "solid border: met"], ["border", "double", "double border: part done"],
    ["border", "10 6", "dashed: planned or not started"], ["border", "3 5", "dotted border: blocked"],
    ["thick", null, "thick outline: critical chain"],
    ["line", null, "line: the right needs the left"],
    ...extra,
  ];
  // columns as wide as their longest label (about 8 px a character at 16 px); four if they fit, else three
  const widthOf = (c) => { const ws = []; items.forEach((it, i) => { const k = i % c; ws[k] = Math.max(ws[k] || 0, 52 + it[2].length * 8 + 14); }); return ws; };
  let cols = 4, cws = widthOf(4); if (cws.reduce((a, b) => a + b, 0) > w - 40) { cols = 3; cws = widthOf(3); }
  const spare = Math.max(0, (w - 40 - cws.reduce((a, b) => a + b, 0)) / cols); cws = cws.map((x) => x + spare);
  const colX = cws.map((_, k) => cws.slice(0, k).reduce((a, b) => a + b, 0));
  const rowH = 30, rows = Math.ceil(items.length / cols);
  const dl = wrapText(drawn, chars(w - 36, 16));
  const h = 56 + rows * rowH + 12 + dl.length * 22;
  o.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="#ffffff" stroke="${INK.rule}" stroke-width="1.5"/>`);
  o.push(`<text x="${x + 18}" y="${y + 32}" font-size="20" font-weight="bold" fill="${INK.text}">KEY</text>`);
  items.forEach(([k, v, label], i) => {
    const cx = x + 20 + colX[i % cols], cy = y + 52 + Math.floor(i / cols) * rowH;
    if (k === "rag") o.push(`<rect data-s="${v}" x="${cx}" y="${cy}" width="26" height="22" rx="4" fill="${RAG[v]}"/><text x="${cx + 13}" y="${cy + 17}" font-size="16" font-weight="bold" text-anchor="middle" fill="#fff">${v}</text>`);
    else if (k === "grey") o.push(`<rect x="${cx}" y="${cy}" width="26" height="22" rx="4" fill="${INK.greyLegFill}" stroke="${INK.greyLeg}" stroke-width="2"/>`);
    else if (k === "id") o.push(`<rect x="${cx}" y="${cy + 1}" width="28" height="20" rx="4" fill="#fff" stroke="${INK.purple}" stroke-width="2"/><text x="${cx + 14}" y="${cy + 16}" font-size="16" font-weight="bold" text-anchor="middle" fill="${INK.purple}">id</text>`);
    else if (k === "border") { o.push(`<rect x="${cx}" y="${cy}" width="40" height="22" rx="4" fill="#fff" stroke="${INK.black}" stroke-width="2"${v && v !== "double" ? ` stroke-dasharray="${v}"` : ""}/>`); if (v === "double") o.push(`<rect x="${cx + 4}" y="${cy + 4}" width="32" height="14" rx="3" fill="none" stroke="${INK.black}" stroke-width="1.3"/>`); }
    else if (k === "thick") o.push(`<rect x="${cx}" y="${cy}" width="40" height="22" rx="4" fill="#fff" stroke="${INK.black}" stroke-width="4.5"/>`);
    else if (k === "fill") o.push(`<rect x="${cx}" y="${cy}" width="40" height="22" rx="4" fill="${INK.blueFill}" stroke="${INK.blue}" stroke-width="2"/>`);
    else if (k === "line") o.push(`<line x1="${cx}" y1="${cy + 11}" x2="${cx + 40}" y2="${cy + 11}" stroke="${INK.soft}" stroke-width="2.5"/>`);
    else if (k === "blueline") o.push(`<rect x="${cx}" y="${cy}" width="40" height="22" rx="4" fill="#fff" stroke="${INK.blue}" stroke-width="3"/>`);
    else if (k === "milestone") o.push(`<line x1="${cx + 20}" y1="${cy - 2}" x2="${cx + 20}" y2="${cy + 24}" stroke="${INK.purple}" stroke-width="2" stroke-dasharray="7 5"/>`);
    else if (k === "faded") o.push(`<rect x="${cx}" y="${cy}" width="40" height="22" rx="4" fill="#fff" stroke="${INK.rule}" stroke-width="1.6"/>`);
    else if (k === "purple") o.push(`<line x1="${cx}" y1="${cy + 11}" x2="${cx + 40}" y2="${cy + 11}" stroke="${INK.purple}" stroke-width="2.5" stroke-dasharray="7 4"/>`);
    o.push(`<text x="${cx + 52}" y="${cy + 17}" font-size="16" fill="${INK.text}">${esc(label)}</text>`);
  });
  dl.forEach((l, i) => o.push(`<text x="${x + 18}" y="${y + 56 + rows * rowH + 18 + i * 22}" font-size="16" fill="${INK.soft}">${esc(l)}</text>`));
  return h;
}

// WHY THIS WORK as a strip for the top of a picture: six numbered lines and WHAT COUNTS, each with its source in grey,
// each held to its line budget (a cut is marked "…"; the brief carries every line whole). Returns the SVG and height.
export function whyStrip(Y, W = 1500, top = 0) {
  if (!Y || Y.missing) return { svg: [], height: 0 };
  const font = 16, lh = 20, n = Math.floor((W - 56) / (font * 0.5)) - 4; // Helvetica runs about half an em a character
  const o = [`<rect x="12" y="${top + 8}" width="${W - 24}" height="HEIGHT" rx="8" fill="${INK.panel}" stroke="${INK.rule}" stroke-width="1.2"/>`];
  let y = top + 32;
  o.push(`<text x="24" y="${y}" font-size="18" font-weight="bold" fill="${INK.blue}">WHY THIS WORK</text><text x="${W - 24}" y="${y}" font-size="16" text-anchor="end" fill="${INK.soft}">each line with its source; the brief has them whole</text>`);
  y += 6;
  const budget = { 1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 1 };
  const item = (lead, text, source, maxLines) => {
    const src = `[${source}]`;
    const room = maxLines * n - lead.length - src.length - 2;
    const body = text.length > room ? fitWords(text, 1e9, Math.max(20, room)) : text;
    // tokens: the lead in bold, the text, the source in grey; wrapped at a word
    const toks = [{ w: lead, k: "b" }, ...body.split(" ").filter(Boolean).map((w) => ({ w, k: "t" })), ...src.split(" ").map((w) => ({ w, k: "s" }))];
    const lines = []; let cur = [], len = 0;
    for (const t of toks) { if (cur.length && len + 1 + t.w.length > n) { lines.push(cur); cur = []; len = 0; } len += (cur.length ? 1 : 0) + t.w.length; cur.push(t); }
    if (cur.length) lines.push(cur);
    for (const l of lines) {
      y += lh;
      const runs = []; for (const t of l) { const last = runs[runs.length - 1]; if (last && last.k === t.k) last.w += " " + t.w; else runs.push({ k: t.k, w: (runs.length ? " " : "") + t.w }); }
      o.push(`<text x="24" y="${y}" font-size="${font}" fill="${INK.text}">${runs.map((r) => r.k === "b" ? `<tspan font-weight="bold">${esc(r.w)}</tspan>` : r.k === "s" ? `<tspan fill="${INK.soft}">${esc(r.w)}</tspan>` : esc(r.w)).join("")}</text>`);
    }
  };
  const short = (src) => src.replace(/harness\/studies\.json/g, "studies.json").replace(/ Requires columns, by code/, " Requires, by code");
  for (const l of Y.lines) if (l.n !== 7) item(`${l.n}.`, l.text, short(l.source), budget[l.n] || 1); // 7 sits under the task's title
  item("WHAT COUNTS:", Y.counts.text, Y.counts.source.replace(/; the generated rule is the research lead's/, "; generated: the lead's rule"), 3);
  const h = y - top + 14;
  o[0] = o[0].replace("HEIGHT", String(h - 8));
  return { svg: o, height: h + 6 };
}

// the six stages in one line: a black tick for each present, a grey dash for each absent (never red, amber or green)
export function stageLine(S, x, y) {
  const parts = ["define", "derive", "identify", "prove", "predict", "explain"].map((k) => S[k] && S[k].on ? `<tspan fill="${INK.black}" font-weight="bold">${k} ✓</tspan>` : `<tspan fill="${INK.rule}">${k} –</tspan>`);
  return `<text x="${x}" y="${y}" font-size="18" fill="${INK.text}"><tspan font-weight="bold" fill="${INK.blue}">WHERE THIS STANDS </tspan>${parts.join(`<tspan fill="${INK.soft}"> · </tspan>`)}</text>`;
}

export function taskPicture(B, { drawn = "" } = {}) {
  const W = 1500, o = [], body = [];
  const strip = whyStrip(B.why, W, 0), SH = strip.height;
  const stages = B.stages || (B.why && (B.why.lines.find((l) => l.n === 7) || {}).stages) || null;
  const head = stages ? 124 : 96;
  // left: stands on
  let ly = head + 50;
  body.push(`<text x="20" y="${head + 30}" font-size="20" font-weight="bold" fill="${INK.text}">WHAT ${esc(B.task)} STANDS ON</text>`);
  const leftBoxes = [];
  const dl = B.standsOn.direct.slice(0, 6);
  if (!dl.length) body.push(`<text x="20" y="${ly + 22}" font-size="17" fill="${INK.soft}">${/^(proved|run)\b/.test(B.standing || "") ? "nothing: it needed nothing first, and it is run" : "nothing: it can start now"}</text>`), ly += 40;
  for (const b of dl) { boxSvg(body, { x: 20, y: ly, w: 380, h: 66, ...b }); leftBoxes.push(ly + 33); ly += 78; }
  if (B.standsOn.direct.length > 6) { body.push(`<text x="20" y="${ly + 18}" font-size="16" fill="${INK.soft}">+${B.standsOn.direct.length - 6} more it requires</text>`); ly += 30; }
  if (B.standsOn.further.length) {
    body.push(`<text x="20" y="${ly + 22}" font-size="17" font-weight="bold" fill="${INK.soft}">one step further back</text>`); ly += 34;
    for (const b of B.standsOn.further.slice(0, 4)) { boxSvg(body, { x: 40, y: ly, w: 360, h: 62, font: 17, ...b }); ly += 72; }
    if (B.standsOn.further.length > 4) { body.push(`<text x="40" y="${ly + 18}" font-size="16" fill="${INK.soft}">+${B.standsOn.further.length - 4} more: ${esc(B.standsOn.further.slice(4).map((b) => b.id).join(", "))}</text>`); ly += 30; }
  }
  // centre: the task and its legs
  const cx = 440, cw = 640;
  let cy = head + 50;
  body.push(`<text x="${cx}" y="${head + 30}" font-size="20" font-weight="bold" fill="${INK.text}">THE TASK AND THE CLAIMS TIED TO IT</text>`);
  const bd = borderOf(B.standing);
  body.push(`<rect x="${cx}" y="${cy}" width="${cw}" height="118" rx="8" fill="${INK.blueFill}" stroke="${B.critical ? INK.black : INK.blue}" stroke-width="${B.critical ? 5 : 2}"${bd.dash ? ` stroke-dasharray="${bd.dash}"` : ""}/>`);
  if (bd.double) body.push(`<rect x="${cx + 6}" y="${cy + 6}" width="${cw - 12}" height="106" rx="6" fill="none" stroke="${B.critical ? INK.black : INK.blue}" stroke-width="1.2"/>`);
  body.push(`<text x="${cx + 16}" y="${cy + 38}" font-size="30" font-weight="bold" fill="${INK.blue}">${esc(B.task)}</text>`);
  body.push(`<text x="${cx + cw - 16}" y="${cy + 36}" font-size="17" text-anchor="end" fill="${INK.text}">${esc(`${bd.word}${B.critical ? " · critical chain" : ""} · layer ${B.layer}`)}</text>`);
  body.push(`<text x="${cx + 16}" y="${cy + 72}" font-size="19" fill="${INK.text}">${esc(fitWords(B.title, 10, chars(cw - 32, 19)))}</text>`);
  body.push(`<text x="${cx + 16}" y="${cy + 102}" font-size="16" fill="${INK.soft}">${esc(`${B.counts.statements} statements tied · ${B.legs.length} claims (legs)`)}</text>`);
  const taskMidY = cy + 59;
  cy += 136;
  const shown = B.legs.slice(0, 5);
  if (!shown.length) { body.push(`<text x="${cx}" y="${cy + 24}" font-size="17" fill="${INK.soft}">no steelman claim is tied to this task</text>`); cy += 40; }
  for (const l of shown) {
    badge(body, cx, cy, l.rag, l.identified);
    const tx = cx + (l.identified ? 84 : 46);
    const ln = twoLines(l.label, chars(cx + cw - tx, 17));
    ln.forEach((t, i) => body.push(`<text x="${tx}" y="${cy + 17 + i * 21}" font-size="17" fill="${INK.text}">${esc(t)}</text>`));
    body.push(`<text x="${tx}" y="${cy + 17 + ln.length * 21}" font-size="16" fill="${INK.soft}">${esc(fitWords(l.carrier ? `carried by ${l.carrier}` : "nothing on record carries it", 12, chars(cx + cw - tx, 16)))}</text>`);
    cy += 28 + ln.length * 21 + 8;
  }
  if (B.legs.length > shown.length) {
    const rest = B.legs.slice(shown.length), c = { G: 0, A: 0, R: 0, grey: 0 }; for (const l of rest) c[l.rag]++;
    body.push(`<text x="${cx}" y="${cy + 20}" font-size="16" fill="${INK.soft}">${esc(`+${rest.length} more claims: ${c.G} G, ${c.A} A, ${c.R} R, ${c.grey} grey (--task ${B.task} --brief)`)}</text>`); cy += 34;
  }
  // right: what waits on it
  const rx = 1110; let ry = head + 50;
  body.push(`<text x="${rx}" y="${head + 30}" font-size="20" font-weight="bold" fill="${INK.text}">WHAT WAITS ON IT</text>`);
  const rightBoxes = [];
  for (const b of B.dependents.slice(0, 6)) { boxSvg(body, { x: rx, y: ry, w: 370, h: 66, ...b }); rightBoxes.push(ry + 33); ry += 78; }
  if (!B.dependents.length) { body.push(`<text x="${rx}" y="${ry + 22}" font-size="17" fill="${INK.soft}">nothing waits on it</text>`); ry += 40; }
  if (B.dependents.length > 6) { body.push(`<text x="${rx}" y="${ry + 18}" font-size="16" fill="${INK.soft}">+${B.dependents.length - 6} more: ${esc(B.dependents.slice(6).map((b) => b.id).join(", "))}</text>`); ry += 30; }
  body.push(`<text x="${rx}" y="${ry + 26}" font-size="18" font-weight="bold" fill="${INK.text}">${B.behind} task${B.behind === 1 ? "" : "s"} behind it in all</text>`); ry += 56;
  // lessons: in whichever side column is shorter (the misfits its stake and its neighbours' register, the relational
  // three always)
  const leftSide = ly + 40 <= ry;
  let lx0 = leftSide ? 20 : rx, lyy = leftSide ? ly + 20 : ry;
  body.push(`<text x="${lx0}" y="${lyy + 20}" font-size="20" font-weight="bold" fill="${INK.text}">LESSONS TO GUARD</text>`); lyy += 30;
  for (const l of B.lessons.slice(0, 6)) { body.push(`<text x="${lx0}" y="${lyy + 20}" font-size="16" fill="${INK.text}">${esc(fitWords(`${l.id}${l.from.includes("always") ? " (always)" : ` (${l.from.join(", ")})`}`, 1e9, chars(380, 16)))}</text>`); lyy += 26; }
  if (B.lessons.length > 6) { body.push(`<text x="${lx0}" y="${lyy + 20}" font-size="16" fill="${INK.soft}">+${B.lessons.length - 6} more (--brief)</text>`); lyy += 26; }
  if (leftSide) ly = lyy; else ry = lyy;
  // requires lines
  for (const y of leftBoxes) o.push(`<path d="M400,${y} C420,${y} 420,${taskMidY} ${cx},${taskMidY}" fill="none" stroke="${INK.soft}" stroke-width="2.5"/>`);
  for (const y of rightBoxes) o.push(`<path d="M${cx + cw},${taskMidY} C${cx + cw + 15},${taskMidY} ${rx - 15},${y} ${rx},${y}" fill="none" stroke="${INK.soft}" stroke-width="2.5"/>`);
  o.push(...body);
  // on record
  let y = Math.max(ly, cy, ry) + 24;
  o.push(`<rect x="12" y="${y}" width="${W - 24}" height="2" fill="${INK.faint}"/>`); y += 34;
  o.push(`<text x="20" y="${y}" font-size="20" font-weight="bold" fill="${INK.text}">ALREADY ON RECORD THAT BEARS ON ${esc(B.task)}  (strongest first; ${B.onRecord.length} in all)</text>`); y += 12;
  const recs = B.onRecord.slice(0, 4);
  if (!recs.length) { o.push(`<text x="20" y="${y + 26}" font-size="17" fill="${INK.soft}">nothing tied yet: ask for --task ${esc(B.task)} after the plan's records land</text>`); y += 40; }
  else { y += 8; o.push(`<text x="20" y="${y + 18}" font-size="16" font-weight="bold" fill="${INK.soft}">what it says</text><text x="760" y="${y + 18}" font-size="16" font-weight="bold" fill="${INK.soft}">kind</text><text x="1010" y="${y + 18}" font-size="16" font-weight="bold" fill="${INK.soft}">where</text>`); y += 26; }
  recs.forEach((r, i) => {
    const ln = [fitWords(r.label, 1e9, Math.floor(730 / (17 * 0.5))).replace(/…+/g, "…")], rh = 8 + ln.length * 21;
    if (i % 2 === 0) o.push(`<rect x="14" y="${y + 2}" width="${W - 28}" height="${rh}" fill="${INK.panel}"/>`);
    ln.forEach((t, k) => o.push(`<text x="20" y="${y + 20 + k * 21}" font-size="17" fill="${INK.text}">${esc(t)}</text>`));
    if (r.more) o.push(`<text x="${W - 24}" y="${y + 20}" font-size="16" text-anchor="end" fill="${INK.purple}">${esc(fitWords(r.more.replace(/ more in .*/, " more"), 1e9, 12))}</text>`);
    o.push(`<text x="760" y="${y + 22}" font-size="16" fill="${INK.text}">${esc(fitWords(`${r.kind}${r.kind === "theorem" ? (r.checked ? ", checked" : ", tree lacks it") : r.rules ? `, ${r.rules}` : ""}`, 8, 30))}</text>`);
    o.push(`<text x="1010" y="${y + 20}" font-size="16" fill="${INK.soft}">${esc(fitWords(r.where, 1, 46))}</text>`);
    y += rh + 4;
  });
  if (B.onRecord.length > 4) { o.push(`<text x="20" y="${y + 22}" font-size="16" fill="${INK.soft}">+${B.onRecord.length - 4} more, with the commands to request each: --task ${esc(B.task)} --brief</text>`); y += 30; }
  // against and lessons, side by side
  y += 20;
  o.push(`<text x="20" y="${y + 20}" font-size="20" font-weight="bold" fill="${INK.text}">AGAINST</text>`);
  let ay = y + 30;
  const ag = B.against.slice(0, 1);
  if (!ag.length) { o.push(`<text x="20" y="${ay + 22}" font-size="17" fill="${INK.soft}">nothing on record</text>`); ay += 30; }
  for (const a of ag) { const ln = twoLines(a, chars(W - 50, 16)); ln.forEach((t, k) => o.push(`<text x="${20 + (k ? 18 : 0)}" y="${ay + 22 + k * 21}" font-size="16" fill="${INK.text}">${esc(t)}</text>`)); ay += 8 + ln.length * 21; }
  if (B.against.length > 1) { o.push(`<text x="20" y="${ay + 22}" font-size="16" fill="${INK.soft}">+${B.against.length - 1} more (--task ${esc(B.task)} --brief)</text>`); ay += 28; }
  y = ay + 24;
  const kh = keySvg(o, 12, y, W - 24, drawn); y += kh + 12;
  const H = Math.ceil(y + SH);
  const out = [`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Helvetica, Arial, sans-serif">`, `<rect width="${W}" height="${H}" fill="#ffffff"/>`, ...strip.svg, `<g transform="translate(0,${SH})">`,
    `<text x="20" y="40" font-size="28" font-weight="bold" fill="${INK.text}">${esc(`${B.task}: ${fitWords(B.title, 10, 70)}`)}</text>`,
    `<text x="20" y="72" font-size="17" fill="${INK.soft}">${esc(B.where || `What is proven relative to this task, and what to request. Red, amber and green mean strength of evidence only.`)}</text>`,
    ...(stages ? [stageLine(stages, 20, 102)] : []), ...o, `</g>`, `</svg>`];
  return { svg: out.join("\n"), width: W, height: H };
}

// one lane of the plan: its tasks by layer, titled boxes, the edges inside the lane, outside requirements named
export function lanePicture(v, laneName, laneMap, { drawn = "" } = {}) {
  const names = v.lanes.map((l) => l.name);
  const li = names.findIndex((n) => n.toLowerCase().startsWith(laneName.toLowerCase()));
  if (li < 0) return { missing: `no lane "${laneName}"; lanes: ${names.join("; ")}` };
  const tasks = v.all.filter((t) => laneMap.get(t.id) === li);
  const byId = new Map(v.all.map((t) => [t.id, t]));
  const layers = [...new Set(tasks.map((t) => t.layer))].sort((a, b) => a - b);
  const W = 1500, colW = (W - 40) / Math.max(1, layers.length), bw = Math.min(330, colW - 24), bh = 116, gap = 26;
  const cols = layers.map((L) => tasks.filter((t) => t.layer === L));
  const H0 = 150 + Math.max(...cols.map((c) => c.length)) * (bh + gap);
  const pos = new Map(); cols.forEach((c, i) => c.forEach((t, j) => pos.set(t.id, { x: 20 + i * colW + (colW - bw) / 2, y: 150 + j * (bh + gap) })));
  const crit = new Set(v.critical.map((c) => c.id));
  const o = [];
  layers.forEach((L, i) => o.push(`<text x="${20 + i * colW + colW / 2}" y="132" font-size="17" text-anchor="middle" fill="${INK.soft}">layer ${L}</text>`));
  for (const t of tasks) for (const r of t.requires) if (pos.has(r)) { const a = pos.get(r), b = pos.get(t.id); o.push(`<path d="M${a.x + bw},${a.y + bh / 2} C${a.x + bw + 20},${a.y + bh / 2} ${b.x - 20},${b.y + bh / 2} ${b.x},${b.y + bh / 2}" fill="none" stroke="${INK.soft}" stroke-width="2.5"/>`); }
  for (const t of tasks) {
    const p = pos.get(t.id);
    boxSvg(o, { x: p.x, y: p.y, w: bw, h: bh, id: t.id, title: t.title, standing: t.standing.words, critical: crit.has(t.id), font: 19, sub: 16, lines: 2 });
    const outside = t.requires.filter((r) => !pos.has(r));
    if (outside.length) o.push(`<text x="${p.x + 12}" y="${p.y + bh - 12}" font-size="16" fill="${INK.purple}">${esc(fitWords(`needs ${outside.join(", ")}`, 8, chars(bw - 24, 16)))}</text>`);
  }
  let y = H0 + 10;
  const kh = keySvg(o, 12, y, W - 24, drawn, [["purple", null, "purple text: a requirement in another lane"]]);
  const H = Math.ceil(y + kh + 12);
  const out = [`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Helvetica, Arial, sans-serif">`, `<rect width="${W}" height="${H}" fill="#ffffff"/>`,
    `<text x="20" y="42" font-size="28" font-weight="bold" fill="${INK.text}">${esc(`Lane: ${names[li]} (${tasks.length} tasks on the route to ${v.target})`)}</text>`,
    `<text x="20" y="74" font-size="17" fill="${INK.soft}">${esc(`One of ${names.length} lanes; the whole plan has ${v.all.length} tasks and parts on ${v.layers} layers, too many to read at 1,500 px in one picture.`)}</text>`, ...o, `</svg>`];
  return { svg: out.join("\n"), width: W, height: H };
}

// a PNG of an SVG by headless Chrome (config picture.chrome or $CHROME); returns the path or null
export function renderPng(svgFile, pngFile, width, height, chrome) {
  const bin = chrome || process.env.CHROME;
  if (!bin || !fs.existsSync(bin)) return { png: null, why: "no Chrome: set picture.chrome in config.json or CHROME" };
  const prof = fs.mkdtempSync(path.join(os.tmpdir(), "evidence-chrome-"));
  try {
    execFileSync(bin, ["--headless=new", "--disable-gpu", "--hide-scrollbars", `--user-data-dir=${prof}`, `--screenshot=${path.resolve(pngFile)}`, `--window-size=${width},${height}`, `file://${path.resolve(svgFile)}`], { stdio: "ignore", timeout: 60000 });
  } catch { /* Chrome exits non-zero on some builds after writing */ }
  fs.rmSync(prof, { recursive: true, force: true });
  return fs.existsSync(pngFile) ? { png: path.resolve(pngFile) } : { png: null, why: "Chrome wrote nothing" };
}

// The big picture with "you are here": the whole route as six lane rows of task chips placed by layer (52 titled boxes
// cannot be read at 1,500 px: a layer column is under 90 px wide), each lane with its legs counted by strength, the
// milestone rules, the critical chain in thick black, the task in hand filled blue, what it needs and what waits on
// it outlined blue, and the task's own lane expanded below into titled boxes with their strongest and weakest legs.
export function bigPicture(v, laneMap, legsByTask, here, { drawn = "", goals = null, why = null } = {}) {
  void goals;
  const W = 1500, o = [];
  const names = v.lanes.map((l) => l.name);
  const lanesN = names.length + (v.all.some((t) => !laneMap.has(t.id)) ? 1 : 0);
  const laneName = (i) => names[i] || "Other";
  const laneIdx = (id) => (laneMap.has(id) ? laneMap.get(id) : names.length);
  const nL = v.layers, left = 250, colW = (W - left - 20) / nL, chipW = Math.min(78, colW - 8), chipH = 25, rowGap = 4;
  const byId = new Map(v.all.map((t) => [t.id, t]));
  const me = here ? byId.get(here) : null;
  const near = new Set(me ? [...me.requires, ...v.all.filter((t) => t.requires.includes(here)).map((t) => t.id)] : []);
  const crit = v.critical.map((c) => c.id), critSet = new Set(crit);
  const rag = (c) => (/green/.test(c) ? "G" : c === "replayed" ? "P" : /amber/.test(c) ? "A" : c === "red" ? "R" : "grey");
  // rows
  const cell = new Map(); for (const t of v.all) { const k = `${laneIdx(t.id)}:${t.layer}`; if (!cell.has(k)) cell.set(k, []); cell.get(k).push(t.id); }
  const rowH = [...Array(lanesN).keys()].map((b) => Math.max(b === (here && laneMap.has(here) ? laneMap.get(here) : -1) ? 100 : 70, Math.max(1, ...[...Array(nL).keys()].map((l) => (cell.get(`${b}:${l + 1}`) || []).length)) * (chipH + rowGap) + 22));
  const top = 136; const rowTop = []; let y = top; for (let b = 0; b < lanesN; b++) { rowTop.push(y); y += rowH[b]; }
  const gridBottom = y;
  const pos = new Map();
  for (const [k, ids] of cell) { const [b, l] = k.split(":").map(Number); ids.sort(); ids.forEach((id, i) => pos.set(id, { x: left + (l - 1) * colW + (colW - chipW) / 2, y: rowTop[b] + 11 + i * (chipH + rowGap) })); }
  // header row: layers and milestones
  for (let l = 1; l <= nL; l++) o.push(`<text x="${left + (l - 0.5) * colW}" y="${top - 12}" font-size="16" text-anchor="middle" fill="${INK.soft}">${l}</text>`);
  o.push(`<text x="${left - 12}" y="${top - 12}" font-size="16" text-anchor="end" fill="${INK.soft}">layer</text>`);
  // lane bands with names and leg counts
  for (let b = 0; b < lanesN; b++) {
    const mine = me && laneIdx(here) === b;
    o.push(`<rect x="14" y="${rowTop[b]}" width="${W - 28}" height="${rowH[b] - 4}" rx="6" fill="${b % 2 ? INK.panel : "#ffffff"}" stroke="${mine ? INK.blue : INK.faint}" stroke-width="${mine ? 2.5 : 1}"/>`);
    o.push(`<text x="24" y="${rowTop[b] + 24}" font-size="17" font-weight="bold" fill="${INK.text}">${esc(fitWords(laneName(b), 4, 24))}</text>`);
    const cnt = { G: 0, P: 0, A: 0, R: 0 }; const seen = new Set();
    for (const t of v.all) if (laneIdx(t.id) === b) for (const l of legsByTask.get(t.id) || []) if (!seen.has(l.claim)) { seen.add(l.claim); const r = rag(l.colour); if (cnt[r] != null) cnt[r]++; }
    let cx = 24; for (const r of ["G", "P", "A", "R"].filter((x) => x !== "P" || cnt.P)) { o.push(`<rect data-s="${r}" x="${cx}" y="${rowTop[b] + 34}" width="56" height="24" rx="4" fill="${RAG[r]}"/><text x="${cx + 28}" y="${rowTop[b] + 52}" font-size="16" font-weight="bold" text-anchor="middle" fill="#fff">${r} ${cnt[r]}</text>`); cx += 64; }
  }
  for (const m of v.milestones.filter((m) => !m.shownOnly)) { const x = left + m.layer * colW; o.push(`<line x1="${x}" y1="${top - 34}" x2="${x}" y2="${gridBottom}" stroke="${INK.purple}" stroke-width="2" stroke-dasharray="7 5"/><text x="${x - 6}" y="${top - 36}" font-size="17" font-weight="bold" text-anchor="end" fill="${INK.purple}">${esc(m.id)}</text>`); }
  // edges: the critical chain, and the task's own requirements and dependents
  const edge = (a, b, col, wd) => { const p = pos.get(a), q = pos.get(b); if (!p || !q) return; const x1 = p.x + chipW, y1 = p.y + chipH / 2, x2 = q.x, y2 = q.y + chipH / 2, mx = (x1 + x2) / 2; o.push(`<path d="M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}" fill="none" stroke="${col}" stroke-width="${wd}"/>`); };
  for (let i = 1; i < crit.length; i++) edge(crit[i - 1], crit[i], INK.black, 3.5);
  if (me) { for (const r of me.requires) edge(r, here, INK.blue, 3); for (const t of v.all) if (t.requires.includes(here)) edge(here, t.id, INK.blue, 3); }
  // chips
  for (const t of v.all) {
    const p = pos.get(t.id), b = borderOf(t.standing.words), isMe = t.id === here, isNear = near.has(t.id), faded = me && !isMe && !isNear && !critSet.has(t.id);
    const stroke = isMe || isNear ? INK.blue : faded ? INK.rule : INK.black;
    const sw = critSet.has(t.id) ? 4 : isMe || isNear ? 3 : 1.6;
    o.push(`<rect x="${p.x}" y="${p.y}" width="${chipW}" height="${chipH}" rx="5" fill="${isMe ? INK.blueFill : "#ffffff"}" stroke="${stroke}" stroke-width="${sw}"${b.dash ? ` stroke-dasharray="${b.dash}"` : ""}/>`);
    if (critSet.has(t.id) && (isMe || isNear)) o.push(`<rect x="${p.x - 4}" y="${p.y - 4}" width="${chipW + 8}" height="${chipH + 8}" rx="7" fill="none" stroke="${INK.black}" stroke-width="2"/>`);
    if (b.double) o.push(`<rect x="${p.x + 4}" y="${p.y + 4}" width="${chipW - 8}" height="${chipH - 8}" rx="3" fill="none" stroke="${stroke}" stroke-width="1.2"/>`);
    o.push(`<text x="${p.x + chipW / 2}" y="${p.y + 18}" font-size="16" font-weight="bold" text-anchor="middle" fill="${faded ? INK.soft : isMe ? INK.blue : INK.text}">${esc(t.id)}</text>`);
  }
  // "you are here" in the lane's own label column, with a blue arrow to the chip
  if (me) { const p = pos.get(here), b = laneIdx(here), ly = rowTop[b] + 82; o.push(`<text x="24" y="${ly}" font-size="17" font-weight="bold" fill="${INK.blue}">you are here: ${esc(here)}</text>`); o.push(`<path d="M${24 + 9.5 * (14 + here.length)},${ly - 6} L${p.x + chipW / 2},${p.y + chipH + 3}" fill="none" stroke="${INK.blue}" stroke-width="2" stroke-dasharray="4 3"/>`); } // to the chip's lower edge, under the row
  // the expanded lane
  let ey = gridBottom + 30;
  if (me) {
    const li = laneIdx(here), lane = v.all.filter((t) => laneIdx(t.id) === li).sort((a, b) => a.layer - b.layer || a.id.localeCompare(b.id));
    o.push(`<text x="20" y="${ey}" font-size="20" font-weight="bold" fill="${INK.text}">${esc(`Your lane, opened: ${laneName(li)} (${lane.length} tasks, by layer; ${here} filled blue)`)}</text>`); ey += 16;
    const per = lane.length <= 7 ? Math.max(5, lane.length) : 7, bw = (W - 40 - (per - 1) * 14) / per, bh = 112;
    lane.forEach((t, i) => {
      const x = 20 + (i % per) * (bw + 14), yy = ey + Math.floor(i / per) * (bh + 14), isMe = t.id === here;
      boxSvg(o, { x, y: yy, w: bw, h: bh, id: bw >= 250 ? `${t.id} · layer ${t.layer}` : t.id, title: t.title, standing: t.standing.words, critical: critSet.has(t.id), fill: isMe ? INK.blueFill : "#ffffff", font: 18, sub: 16, lines: 2 });
      if (near.has(t.id) || isMe) o.push(`<rect x="${x - 3}" y="${yy - 3}" width="${bw + 6}" height="${bh + 6}" rx="8" fill="none" stroke="${INK.blue}" stroke-width="2.5"/>`);
      const ls = (legsByTask.get(t.id) || []).map((l) => rag(l.colour));
      const order = ["G", "P", "A", "R"], present = order.filter((r) => ls.includes(r));
      const chipsAt = yy + bh - 30;
      if (!ls.length) o.push(`<text x="${x + 12}" y="${chipsAt + 18}" font-size="16" fill="${INK.soft}">no claim tied</text>`);
      else {
        const pick = present.length ? uniqArr([present[0], present[present.length - 1]]) : [];
        let cx = x + 12;
        for (const r of pick) { const n = ls.filter((q) => q === r).length; o.push(`<rect data-s="${r}" x="${cx}" y="${chipsAt}" width="54" height="24" rx="4" fill="${RAG[r]}"/><text x="${cx + 27}" y="${chipsAt + 18}" font-size="16" font-weight="bold" text-anchor="middle" fill="#fff">${r} ${n}</text>`); cx += 62; }
        const g = ls.filter((q) => q === "grey").length; if (g) o.push(`<text x="${cx + 4}" y="${chipsAt + 18}" font-size="16" fill="${INK.soft}">– ${g}</text>`);
      }
      if (isMe && bw >= 250) o.push(`<text x="${x + bw - 12}" y="${chipsAt + 18}" font-size="16" font-weight="bold" text-anchor="end" fill="${INK.blue}">you are here</text>`);
    });
    ey += Math.ceil(lane.length / per) * (bh + 14) + 10;
  }
  const kh = keySvg(o, 12, ey, W - 24, drawn, [["blueline", null, "blue outline: what it needs, what waits"], ["milestone", null, "purple dashes: milestone reached"], ["faded", null, "grey border: elsewhere on the route"]]);
  // WHY THIS WORK at the top: Study's M-1, mission and study, the milestone and the task in the plan's words
  const ws = whyStrip(why, W, 0);
  const strip = ws.svg, SH = ws.height;
  const H = Math.ceil(ey + kh + 12 + SH);
  const head = [
    `<text x="20" y="40" font-size="26" font-weight="bold" fill="${INK.text}">${esc(`The route to ${v.target}: ${v.all.length} tasks on ${v.layers} layers${me ? ` · you are at ${here}` : ""}`)}</text>`,
    `<text x="20" y="70" font-size="17" fill="${INK.soft}">${esc(me ? `${whereLine(v, laneMap, here)} Lanes as rows, chips by layer; your lane is opened below.` : "Lanes as rows, chips by layer. Red, amber and green mean strength of evidence only.")}</text>`];
  return { svg: [`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Helvetica, Arial, sans-serif">`, `<rect width="${W}" height="${H}" fill="#ffffff"/>`, ...strip, `<g transform="translate(0,${SH})">`, ...head, ...o, `</g>`, `</svg>`].join("\n"), width: W, height: H };
}
const uniqArr = (a) => [...new Set(a)];

// where a task sits on the big picture, in one line, the same on both images
export function whereLine(v, laneMap, id) {
  const t = v.all.find((x) => x.id === id); if (!t) return "";
  const li = laneMap.has(id) ? laneMap.get(id) : -1, lane = li >= 0 ? v.lanes[li].name : "no lane";
  const k = v.critical.findIndex((c) => c.id === id);
  return `Where ${id} sits: layer ${t.layer} of ${v.layers}; lane ${lane}; ${k >= 0 ? `position ${k + 1} of ${v.critical.length} on the critical chain` : "not on the critical chain"}.`;
}
