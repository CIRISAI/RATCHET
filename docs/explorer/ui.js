// The explorer's building blocks: a small closed set, after CIRISClient's CSD/5 primitive registry
// (packaging/csd5/ui_primitives.json). The page draws nothing outside them; check_explorer.py refuses an element in the
// view, the sheet or the footer that is neither one of these (data-b="<name>") nor plain text markup inside one.
//
//   CardShell   a titled card                         <section data-b="CardShell">, title in <h3>
//   ItemRow     one line in a list; picking opens it   <div role=button data-b="ItemRow" data-pick=...>
//   FieldRow    label: value                          <div data-b="FieldRow">
//   Chip        one status word                       <span data-b="Chip">
//   Metric      one number with its label              <div data-b="Metric">; drawn only from an answered read (L4)
//   StateBlock  the area a read fills, in one state    <div data-b="StateBlock" data-state=...> (L2, L3)
//   Sheet       the panel for the picked item          <aside data-b="Sheet"> (beside the view; below it on a phone)
//   Document    long or technical text, closed         <details data-b="Document">
//   Action      a control; a disabled one says why     <button|a|label data-b="Action"> (L5)
//   Choice      one question with set answers          <label data-b="Choice"> holding a <select>
//   GraphView   a drawn graph (holon-draw), or arrows  <div|svg data-b="GraphView">
//   Media       a picture with its alt text, caption   <figure data-b="Media" data-origin=...> (L10: never bare; the origin
//               and where it came from                 says what it is, e.g. a screenshot of the app, not a generated image)
//
// Depth is by picking, as in the app: a list of ItemRows, then the picked item's Sheet, then closed Documents in it.

export const BLOCKS = ["CardShell", "ItemRow", "FieldRow", "Chip", "Metric", "StateBlock", "Sheet", "Document", "Action", "Choice", "GraphView", "Media"];
// the states a StateBlock may be in (a subset of CSD/5's seventeen, plus this page's "not published here")
export const STATES = ["loading", "populated", "empty", "error", "not_published_here", "incomplete"];

export const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pickAttr = (p) => (p ? ` data-pick="${esc(JSON.stringify(p))}"` : "");

export function card(title, body, o = {}) {
  return `<section data-b="CardShell" class="card ${o.cls || ""}"${pickAttr(o.pick)}${o.pick ? ' tabindex="0" role="button"' : ""}${o.id ? ` id="${o.id}"` : ""}${o.key ? ` data-key="${esc(o.key)}"` : ""}>` +
    `${title ? `<h3 class="card-t">${title}${o.chip || ""}</h3>` : ""}${body || ""}</section>`;
}
// an ItemRow is a div with the button role, so that the Chips in it may be picked too
export function item(label, o = {}) {
  return `<div data-b="ItemRow" class="item${o.sel ? " sel" : ""}${o.cls ? " " + o.cls : ""}"${pickAttr(o.pick)}${o.pick ? ' tabindex="0" role="button"' : ""}${o.title ? ` title="${esc(o.title)}"` : ""}>` +
    `<span class="item-l">${label}</span>${o.sub ? `<span class="item-s">${o.sub}</span>` : ""}${o.flag ? `<span class="item-f">${o.flag}</span>` : ""}</div>`;
}
export const field = (label, value) => `<div data-b="FieldRow" class="field"><span class="k">${esc(label)}</span><span class="v">${value}</span></div>`;
export const fields = (rows) => rows.filter(Boolean).map(([k, v]) => field(k, v)).join("");
export function chip(word, tone = "", o = {}) {
  if (o.pick) return `<button data-b="Chip" class="chip ${tone}${o.cls ? " " + o.cls : ""}"${pickAttr(o.pick)}${o.title ? ` title="${esc(o.title)}" aria-label="${esc(o.title)}"` : ""}>${esc(word)}</button>`;
  return `<span data-b="Chip" class="chip ${tone}${o.cls ? " " + o.cls : ""}"${o.title ? ` title="${esc(o.title)}"` : ""}>${esc(word)}</span>`;
}
// L4: a Metric shows a value only when the read that produced it was answered; otherwise it is not drawn
export function metric(value, label, o = {}) {
  if (value === undefined || value === null || value === "") return "";
  return `<div data-b="Metric" class="metric${o.cls ? " " + o.cls : ""}"><span class="mv">${esc(value)}</span> <span class="ml">${esc(label)}</span></div>`;
}
export function state(st, inner) {
  if (!STATES.includes(st)) throw new Error("not a StateBlock state: " + st);
  return `<div data-b="StateBlock" data-state="${st}" class="state state-${st}">${inner || ""}</div>`;
}
export const doc = (summary, body, o = {}) => `<details data-b="Document" class="doc${o.cls ? " " + o.cls : ""}"${o.id ? ` id="${o.id}"` : ""}${o.open ? " open" : ""}><summary>${summary}</summary>${body}</details>`;
export const TECH = (html) => doc("In technical terms", html, { cls: "tech" });
// an Action: a button (data-act), a link (href), or disabled with its reason drawn beside it (L5)
export function action(label, o = {}) {
  if (o.href) return `<a data-b="Action" class="action${o.cls ? " " + o.cls : ""}" href="${esc(o.href)}" target="_blank" rel="noopener">${esc(label)}</a>`;
  const attrs = Object.entries(o.data || {}).map(([k, v]) => ` data-${k}="${esc(v)}"`).join("");
  if (o.reason) return `<button data-b="Action" class="action" disabled${attrs}>${esc(label)}</button><span class="reason">${esc(o.reason)}</span>`;
  return `<button data-b="Action" class="action${o.cls ? " " + o.cls : ""}"${attrs}${o.id ? ` id="${o.id}"` : ""}>${esc(label)}</button>`;
}
export function fileAction(label, id, o = {}) {
  return `<label data-b="Action" class="action">${esc(label)}<input id="${id}" type="file" ${o.dir ? "webkitdirectory " : ""}multiple${o.accept ? ` accept="${o.accept}"` : ""} hidden></label>`;
}
export function choice(label, id, options, value, o = {}) {
  const opts = options.map(([v, t, dis]) => `<option value="${esc(v)}"${String(v) === String(value) ? " selected" : ""}${dis ? " disabled" : ""}>${esc(t)}</option>`).join("");
  return `<label data-b="Choice" class="choice"${o.title ? ` title="${esc(o.title)}"` : ""}><span class="cl">${esc(label)}</span><select id="${id}">${opts}</select></label>`;
}
// text read from a record, the map or a contract: data, not the page's own words
export const data = (s, tag = "span") => `<${tag} class="data">${esc(s)}</${tag}>`;
export const hint = (s) => `<p class="hint">${s}</p>`;

// L10: a picture is drawn only with its alt text, a caption and its origin (what it is and where it is served from)
export function media(src, alt, caption, origin, o = {}) {
  if (!src || !alt || !caption || !origin) throw new Error("Media needs src, alt, caption and origin: " + src);
  return `<figure data-b="Media" class="media${o.cls ? " " + o.cls : ""}" data-origin="${esc(origin)}"><img src="${esc(src)}" alt="${esc(alt)}" loading="lazy" decoding="async"${o.w ? ` width="${o.w}" height="${o.h}"` : ""}>` +
    `<figcaption>${esc(caption)} <span class="credit">${esc(origin)}</span></figcaption></figure>`;
}
