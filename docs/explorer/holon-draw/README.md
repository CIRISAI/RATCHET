# docs/explorer/holon-draw: the engine the explorer draws with

`draw.js` and `text.js` are **byte copies** of holon-draw's browser backend and text provider, and `screen.js` is a
**byte copy** of the page-side helper CIRISHolon's own ported pages use. All three were taken from CIRISHolon main at
commit **a752ca856** (`a752ca8564623338e70549dcb383b61c3dea7e37`, 2026-12-05). None of them is edited here.

| file | sha256 | source (path @ the commit that last changed it; copied at a752ca856) |
|---|---|---|
| draw.js | 9a8d211c0d6044811fc54a222c75d645f20d595b30fe686a78aa7dc1cabe1f51 | engine/crates/holon-draw/web/draw.js @ b29b8304 |
| text.js | 9ec85f6db6f36613432d07a477eff59338ff52bca46ff2e84523381fc4dcda40 | engine/crates/holon-draw/web/text.js @ 22b2a2e5 |
| screen.js | a5f3956f75355d286ec49f9246c6942a8a7b2c94c9770bc80ca1135f9d019b19 | docs/holon-draw/screen.js @ 4e5cec9d |

`screen.js` is not engine code: it is CIRISHolon's page helper (its own header says so). It packs holon-draw SCREEN
records (lines, discs, quads, text runs) in CSS pixels and hands them to `draw.js` in paint order. CIRISHolon's
`docs/holon-draw/` vendors an older `draw.js` (f206a4f); this copy takes the engine's `draw.js` as it is at a752ca856,
which keeps the same `createDrawer` / `KIND` / `INSTANCE_BYTES` / screen-batch contract `screen.js` uses.

To move them forward: copy the three files again from a named CIRISHolon commit, update this table
(`sha256sum *.js`), and rerun `tools/trace_explorer/check_explorer.py`. The explorer workflow `cmp`s these files against the CIRISHolon commit pinned in `tools/trace_explorer/sources.json`.
