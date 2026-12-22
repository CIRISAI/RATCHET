# Where these files come from

`tools/evidence/` is CIRISHolon's evidence tool, copied on 2026-12-22 from CIRISHolon `main` at `5c405b3f` (both
repositories are AGPL-3.0). `DESIGN.md` and `HANDOVER.md` are CIRISHolon's and describe that repository's use; the paths
in them are CIRISHolon's.

Every `.mjs`, `.sh` and `.md` file is byte for byte CIRISHolon's, except:

| File | What changed | Why |
|---|---|---|
| `runs.mjs` | `setRunNames`, `runNames`, `planStem`; the folders searched and the words that mark a results document and a plan are read from `config.json` `runs` (`roots`, `results`, `plan`). The defaults are CIRISHolon's | CIRISHolon's `study/proposal/TOOLING.md`, "The adapter points": RATCHET's plans are `PREREG_*`, its reports `*_RESULTS.md` or `RESULT.md`, under `experiments/` |
| `predictions.mjs` | reads the same names; a plan whose name opens with the plan word (`PREREG_X.md`) has the stem `X` | without it every such plan counted as read |
| `graph.mjs` | one line: `setRunNames(config.runs)` after the config is read | |
| `config.json` | written here: RATCHET's three Study stores, its task pattern, its questions file, its `runs` names | |

Not copied: `met.json`, `overrides.gantt_path_audit.json`, `lean_builds.json` (CIRISHolon's own data).

With the defaults, the tool's 81 tests pass unchanged. The other adapter points in `TOOLING.md` (the Lean namespace and
root, the word "steelman" in printed text, the paper's paths) are not done. These changes are offered back to CIRISHolon,
whose proposal asks that its names leave the code for `config.json`; sending them is the research lead's call.
