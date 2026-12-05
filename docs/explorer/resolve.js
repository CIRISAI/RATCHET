// Which shipped string a manifest segment's text is. The strings are fetched from GitHub at the pinned agent commit
// (the localized string files, JSON) and from ./data/pack/prompts/<lang>.json (the stage prompt files' fields, which
// are YAML at the commit; build_pack.py lifts their fields out). A fetched file is used only when its sha256 is the
// one pack.json records for it.
//
// A segment resolves (1) by its sha256: the sha256 of a string's text, or of that text stripped of surrounding white
// space; else (2) by containment: a string of at least 32 characters found inside the segment's text (a template's
// longest literal piece, for strings with {placeholders}); and for accord or identity_base segments (3) inside an
// ethics text the accord manifest names. This follows the method build_bundle.py used before the page went public.

import { sha256hex } from "./reader.js";

const PRE = 32;
export function rawUrl(repo, commit, path) { return `https://raw.githubusercontent.com/${repo}/${commit}/${path}`; }

function flatten(o, prefix, out) {
  if (Array.isArray(o)) o.forEach((v, i) => flatten(v, prefix.concat(String(i)), out));
  else if (o && typeof o === "object") for (const [k, v] of Object.entries(o)) flatten(v, prefix.concat(k), out);
  else if (typeof o === "string") out[prefix.join(".")] = o;
}

export class Resolver {
  constructor(pack, dataDir) { this.pack = pack; this.data = dataDir; this.langs = {}; this.accord = {}; this.notes = []; }

  async fetchVerified(path, want) {
    const r = await fetch(rawUrl(this.pack.agent_repo, this.pack.agent_commit, path));
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
    const buf = await r.arrayBuffer();
    const got = await sha256hex(new Uint8Array(buf));
    if (want && got !== want) throw new Error(`${path}: sha256 ${got.slice(0, 12)} is not pack.json's ${want.slice(0, 12)}`);
    return new TextDecoder().decode(buf);
  }

  async lang(lang) {
    if (this.langs[lang]) return this.langs[lang];
    const p = (async () => {
      const strings = {};          // key -> {text, src, path}
      for (const f of this.pack.localized.files.filter((x) => x.lang === lang)) {
        try {
          const flat = {};
          flatten(JSON.parse(await this.fetchVerified(f.path, f.sha256)), [], flat);
          for (const [k, v] of Object.entries(flat)) strings[(f.key_prefix || "") + k] = { text: v, src: "strings", path: f.path };
        } catch (e) { this.notes.push(String(e.message || e)); }
      }
      try {
        const r = await fetch(`${this.data}pack/prompts/${lang}.json`);
        if (r.ok) for (const [k, v] of Object.entries(await r.json())) strings[k] = { text: v.text, src: "prompt", path: v.path };
      } catch (e) { this.notes.push(`prompts/${lang}.json: ${e.message}`); }
      const bySha = {}, pre = {};
      for (const [k, v] of Object.entries(strings)) {
        for (const t of new Set([v.text, v.text.trim()])) if (t) { const h = await sha256hex(t); (bySha[h] = bySha[h] || []).push(k); }
        const v2 = v.text.trim();
        if (v2.includes("{")) {
          const pieces = v2.split(/\{[^{}]*\}/);
          const anchor = pieces.reduce((a, b) => (b.length > a.length ? b : a), "").trim();
          if (anchor.length >= PRE) (pre[anchor.slice(0, PRE)] = pre[anchor.slice(0, PRE)] || []).push([k, anchor, "template"]);
        } else if (v2.length >= PRE) (pre[v2.slice(0, PRE)] = pre[v2.slice(0, PRE)] || []).push([k, v2, "contains"]);
      }
      return { strings, bySha, pre };
    })();
    this.langs[lang] = p;
    return p;
  }

  async accordTexts(lang) {
    const files = this.pack.accord.files.filter((f) => f.path && (f.name.includes(`_${lang}.`) || f.name.includes("_en.")));
    const out = {};
    for (const f of files) {
      if (!this.accord[f.name]) this.accord[f.name] = this.fetchVerified(f.path, f.actual).catch((e) => { this.notes.push(String(e.message)); return ""; });
      out[f.name] = await this.accord[f.name];
    }
    return out;
  }

  // [{src, lang, key|file|name, how, chars?}]
  async resolve(seg, text, lang) {
    lang = lang || "en";
    const out = [];
    const langs = [...new Set([lang, "en"])];
    for (const lg of langs) {
      const L = await this.lang(lg);
      for (const k of L.bySha[seg.sha256] || []) out.push({ src: L.strings[k].src, lang: lg, key: k, how: "sha256" });
      if (out.length) return out;
    }
    for (const t of this.pack.templates.templates) if (t.actual === seg.sha256) return [{ src: "template", name: t.name, how: "sha256" }];
    if (!text) return out;
    const seen = new Set();
    for (const lg of langs) {
      const L = await this.lang(lg);
      for (let i = 0; i + PRE <= text.length; i++) {
        const c = L.pre[text.slice(i, i + PRE)];
        if (!c) continue;
        for (const [k, lit, how] of c) if (!seen.has(k) && text.startsWith(lit, i)) { seen.add(k); out.push({ src: L.strings[k].src, lang: lg, key: k, how, chars: lit.length }); }
      }
    }
    out.sort((a, b) => (b.chars || 0) - (a.chars || 0));
    out.splice(8);
    if ((seg.kind === "accord" || seg.kind === "identity_base") && text.trim().length >= 40) {
      const texts = await this.accordTexts(lang);
      for (const [name, body] of Object.entries(texts)) if (body.includes(text.trim())) { out.unshift({ src: "accord", file: name, how: "inside_file" }); break; }
    }
    return out;
  }

  async stringText(key, lang) {
    for (const lg of [...new Set([lang || "en", "en"])]) { const L = await this.lang(lg); if (L.strings[key]) return { lang: lg, ...L.strings[key] }; }
    return null;
  }
}
