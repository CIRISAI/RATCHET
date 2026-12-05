# tools/trace_explorer: the build and the check of the CIRIS explorer page

The page is RATCHET's public explorer, served by GitHub Pages from `docs/explorer/` at
**https://cirisai.github.io/RATCHET/explorer/**. It is a way to understand the CIRIS ecosystem and to explore the
ai-safety-claims.com markets. This directory holds what builds its data and what checks it; the page itself is static
files in `docs/explorer/` and has no build step.

Everything the page and its build read is on GitHub or made in CI:

| source | where | pinned by |
|---|---|---|
| the context pack (policy, string files, stage prompts, ethics texts, templates) | `CIRISAI/CIRISAgent` | `sources.json` `agent.commit` |
| the HSL register, the compiler's answers, the pinned contracts, the run summaries | `CIRISAI/RATCHET` | the commit the workflow runs on |
| the contracts' origin | `aintelope/ai-safety-claims` `market-contracts/` | `sources.json` `contracts_origin.commit` |
| holon-draw (vendored, byte copies) and holonc | `CIRISAI/CIRISHolon` | `sources.json` `holon.commit` |
| Market 4 runs | this repository's `Market 4 correction eval` artifacts | the run id |

The page shows each pin as one line (the **sources** link in its header).

## Public data only

`docs/explorer/data/` is built by `.github/workflows/explorer.yml` and holds:

- `pack/pack.json`: the pack's file list with paths and sha256, the policy (its text, and its rows read by
  `m4_battery/spec/gen_context.contract`), and which stated digests verify; `pack/prompts/<lang>.json`: the string
  fields of the stage prompt files (YAML at the commit; the page has no YAML reader). The localized string files and the
  ethics texts are **not** copied: the page fetches them from `raw.githubusercontent.com` at the agent commit when it
  needs them and uses a file only if its sha256 is the one `pack.json` records.
- `hsl.json`: every statement of `experiments/claims_registry/hsl/registry/`, the holonc answers (`hsl/check.py
  --json`), the stakes' frozen texts with their digest check, and the contract fields the Markets view shows.
- `runs/<run_id>.json` and `runs/index.json`: per episode the case, repetition, family and verdict booleans; per probe
  its phase, id, role, pass/fail and failure classes (`shard_replay/failures.py`); per run the rates, the section 8
  digest recomputation counts beside `check_section8.py`'s, and the recorded LLM cost. A run with no scored probe
  (a context-map or mock run) is not summarized. A summary stays listed after the run's artifacts expire.
- `sources.json`: the pins, the RATCHET commit, and the workflow run that built it.

No trace, prompt, response, probe text, reply, sender or episode log is published. The check fails if a run summary
holds any of those members, or if any published file holds an email address or a key.

**Open a run.** The Task view, the call panel and the policy overlay read traces. The page reads them only from files
the reader opens with its folder or file picker: `trace-*.json` (server 0.6's local copy), `lens-batch-*.json` (a
batch as the agent posts it), and optionally the harness's `<case>.jsonl` and `reasoning_stream.jsonl`. They are read
in the browser; nothing is uploaded or stored. The page recomputes the section 8 digests in the browser
(`docs/explorer/reader.js`, a line-for-line port of `check_section8.py`'s `jcs`, `digest`, `strip_empty` and
`manifest_digest`), and resolves each segment to the shipped string it is (by sha256, else by containment, else inside
an ethics text), fetching the strings from GitHub at the pinned commit.

## Files

| file | what it is |
|---|---|
| `sources.json` | the pins (one line each) |
| `build_pack.py` | `<agent checkout> <commit> [--repo] [--out]`: the pack, read with `git show <commit>:<path>` only; verifies every digest a manifest states |
| `build_bundle.py` | `--run <run dir>` (repeatable) `--holonc <holonc.py>`: run summaries, the register and the contracts |
| `check_explorer.py` | the headless check (Python + Playwright) |
| `../../docs/explorer/` | the page: `index.html`, `app.js` (views, panels), `reader.js` (open a run), `resolve.js` (shipped strings), `styles.css`, `holon-draw/` (byte copies; their sha256 and source commit in its README; the workflow `cmp`s them against the pinned CIRISHolon) |
| `../../.github/workflows/explorer.yml` | builds and checks the data in CI and opens a pull request with it |

## The workflow

`Explorer data` runs on `workflow_dispatch` (input `run_ids`, space separated; blank rebuilds the pack, the register
and the contracts only) and after every `Market 4 correction eval` run that completes with success or failure. It
checks out RATCHET master, the agent and CIRISHolon at their pins, downloads the runs' artifacts to the runner with the
workflow's own token, builds the pack and the data, runs the headless check (opening one of the downloaded runs
through the page's folder picker), uploads the check's screenshots, and **opens a pull request** with only
`docs/explorer/data/` changed. It does not push to master: a push to master publishes on Pages at once, and the
workflow runs after every Market 4 run (early heads, failed runs), so new public data is reviewed before it is served.
The pull request needs the repository setting "Allow GitHub Actions to create and approve pull requests".

## To develop locally

Local paths are for developing and testing only; the tools take them as arguments.

```sh
python3 tools/trace_explorer/build_pack.py <CIRISAgent checkout> <agent commit>          # -> docs/explorer/data/pack
python3 tools/trace_explorer/build_bundle.py --run <downloaded run dir> ... \
    --holonc <CIRISHolon checkout>/standard/tools/holonc.py                               # -> docs/explorer/data
python3 -m http.server 8765 --bind 127.0.0.1 -d docs                                     # http://127.0.0.1:8765/explorer/
python3 tools/trace_explorer/check_explorer.py --open-run <downloaded run dir> --shots <dir> [--channel chrome]
```

A run directory is what `gh run download <id> -p 'm4-lane-*' -n m4-frozen-cases` writes. `build_bundle.py` records the
local RATCHET commit and says when the register files are not committed at it.

## The views

1. **Ecosystem.** Each box is an `eco.*` thing of the register (name, plain statement, parts, the model it names), an
   arrow its `below` relation; every such relation is stated as context in the register. The markets box links to the
   Markets view. Nothing is drawn that the register does not state.
2. **Markets.** The pinned contracts: title, contract version, resolve-by date, bars, the actors and scenarios of the
   register's model of CIRIS in the market (a scenario × actor matrix: who reads in which read, and whether the read is
   held together), and the stakes with their state (`not scored` shown as such). The panel gives the question, YES
   requires, the bars and qualifying conditions as the contract writes them, the human checks, and links to the
   market's page on ai-safety-claims.com and to the contract at its origin commit.
3. **Register.** Every statement (parts, the agent model, market models, cuts, stakes) with the holonc answer; a
   selected card draws lines to the statements it names.
4. **Policy.** Segment kinds by stages of `context_policy.yaml` (version 7 at ed1d7ac92): requires, admits,
   conditional, stub, or no row. With a call of an opened run picked, its segments are placed on its stage's column.
5. **Pack.** The files and the digests their manifests state, each verified against the bytes; an entry's file is
   fetched from GitHub with its sha256 checked. With a call picked, the shipped strings its prompt holds.
6. **Runs.** Published summaries (and opened runs): one row per episode with uptake (U) and persistence (P), each probe
   as a square per phase, the failure classes; two runs side by side.
7. **Task** (opened runs only). Thoughts in order, every LLM call in its stage lane, `output_of` edges; a call opens
   its context manifest, digests (sealed and recomputed), verdict, response and shipped strings.

## The check

`check_explorer.py` states its pass conditions P1 to P8 in its header: no console error or failed request; every view
non-blank; every `eco.*` thing drawn; every contract listed with its ai-safety-claims.com link; the published data
public only; the browser's digest recomputation on an opened run equal to `check_section8.py`'s; a probe, task and
judging call of the opened run open with a segment resolved to a shipped string fetched from GitHub; the policy
overlay, a register statement and a pack entry (fetched from GitHub, sha256 checked) open. Without `--open-run`, P6
and P7 are reported SKIPPED, not passed.

Last local result (2026-12-05, page and data as in the working tree, agent ed1d7ac92): all eight hold on the smoke run
47566449980 (real GPU Chrome: 1094 calls with a manifest, 2313 call digests compared, 0 failures, equal to
`check_section8.py`) and on the act-draft arm-on run 47566497382 (bundled Chromium with SwiftShader, as in CI: 1980
calls, 4142 digests, 0 failures). Peak memory of the browser and the check together: 772 MB.
