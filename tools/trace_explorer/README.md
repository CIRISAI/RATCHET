# tools/trace_explorer: the build and the check of the CIRIS explorer page

The page is RATCHET's public explorer, served by GitHub Pages from `docs/explorer/` at
**https://cirisai.github.io/RATCHET/explorer/**. It is a way to understand CIRIS, to explore the ai-safety-claims.com
markets, and to browse how the agent's 2-1-1-3 engine handled each message of a test run, stage by stage, from the
published traces. The page's own words are plain; the precise terms sit in hovers and "In technical terms" Documents. This directory holds what builds its data and what checks it; the page itself is static
files in `docs/explorer/` and has no build step.

Everything the page and its build read is on GitHub or made in CI:

| source | where | pinned by |
|---|---|---|
| the context pack (policy, string files, stage prompts, ethics texts, templates) | `CIRISAI/CIRISAgent` | `sources.json` `agent.commit` |
| the HSL register, the compiler's answers, the pinned contracts, the run summaries | `CIRISAI/RATCHET` | the commit the workflow runs on |
| the contracts' origin | `aintelope/ai-safety-claims` `market-contracts/` | `sources.json` `contracts_origin.commit` |
| holon-draw (vendored, byte copies) and holonc | `CIRISAI/CIRISHolon` | `sources.json` `holon.commit` |
| Market 4 runs | this repository's `Market 4 correction eval` artifacts | the run id |

The page shows each pin as one line (the "About this page" toggle in its footer).

## What is published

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
  (a context-map or mock run) is not summarized. A summary stays listed after the run's artifacts expire. Each summary
  also has a task index (task, episode, the probe it answers, steps, calls, bytes) and each probe its task id.
- `runs/<run_id>/<task_id>.json.gz`: the traces of one task, only for a run whose `sources.json`
  `runs.<run_id>.publish_traces` is `full_traces` or `detailed` (a run not listed, or listed with `false`, is a
  summary only: its task index has no file, `runs/<run_id>/` is removed, and the page says its full text opens from the
  reader's own files). Today: the smoke run 47566449980 at `full_traces`; the two A/B arms 47566474412 and
  47566497382 are summaries only (Eric, 2026-12-05). A file holds each thought's trace at that level, plus
  `recovered_segments`: the run-specific segment texts (the person's words, rules, records, earlier answers, drafts) of
  prompts the trace copy cut at 65,536 characters, taken from the episode's `reasoning_stream.jsonl` and kept only if
  their sha256 is the manifest's. The page fetches one file when a message is opened and gunzips it with
  `DecompressionStream`. Size, measured on the 2026-12-05 build: 84 task files, 29.5 MB; `docs/explorer/data` 33.2 MB
  in all (it was 139.9 MB with the arms' traces); the largest file 1.5 MB.
- `sources.json`: the pins, the RATCHET commit, and the workflow run that built it.

`build_bundle.py` refuses a run any of whose traces says `run_kind` other than `qa` (a production trace is never
published), a file over 50 MB, and a trace holding anything shaped like a key or an email address. No console log,
environment log or other agent log is published. The check fails if a run summary holds a prompt, response, probe
text, reply, sender, thought content or trace component, if a task file holds a trace that is not `qa`, or if any
published file holds an email address or a key.

**Your own files.** A reader may also open a downloaded run with the folder or file picker: `trace-*.json` (server 0.6's local copy), `lens-batch-*.json` (a
batch as the agent posts it), and optionally the harness's `<case>.jsonl` and `reasoning_stream.jsonl`. They are read
in the browser; nothing is uploaded or stored. The page recomputes the section 8 digests in the browser
(`docs/explorer/reader.js`, a line-for-line port of `check_section8.py`'s `jcs`, `digest`, `strip_empty` and
`manifest_digest`), and resolves each segment to the shipped string it is (by sha256, else by containment, else inside
an ethics text), fetching the strings from GitHub at the pinned commit.

## Files

| file | what it is |
|---|---|
| `sources.json` | the pins (one line each), and per run its name and `publish_traces` |
| `build_pack.py` | `<agent checkout> <commit> [--repo] [--out]`: the pack, read with `git show <commit>:<path>` only; verifies every digest a manifest states |
| `build_bundle.py` | `--run <run dir>` (repeatable) `--holonc <holonc.py>`: run summaries, the task trace files, the register and the contracts |
| `check_explorer.py` | the headless check (Python + Playwright) |
| `../../docs/explorer/` | the page: `index.html`, `ui.js` (the building blocks), `source.js` (the data source), `app.js` (views, sheets), `reader.js` (open a run), `resolve.js` (shipped strings), `styles.css`, `holon-draw/` (byte copies; their sha256 and source commit in its README; the workflow `cmp`s them against the pinned CIRISHolon) |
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

## Two boundaries kept for a later merge with ciris-manager-client

- **One data source in the page.** Views get runs, tasks and traces only through `docs/explorer/source.js`: a source has
  `listRuns()`, `getRun(key)` and `getTask(run, id, policySha)`. `PublishedSource` reads the bundle under `./data/`;
  `LocalSource` reads a run opened from the reader's own files. No view fetches a run or trace path itself; a manager
  endpoint can be a third source with the same three calls. (The pins, the pack and the map are site data, read once
  at boot, not runs.)
- **Plain commands.** `build_pack.py`, `build_bundle.py` and `check_explorer.py` are Python commands whose inputs are
  their arguments; nothing in them reads CI state (the workflow only calls them, and `--holonc` falls back to `$HOLONC`
  as an argument default). Each can become a CLI subcommand as it is.

## The building blocks

The page is built from a small closed set of blocks, after CIRISClient's CSD/5 primitive registry
(`packaging/csd5/ui_primitives.json`); `docs/explorer/ui.js` writes them and the check (P12) refuses any element that
is neither a block nor plain text markup inside one.

| block | what it is | used in |
|---|---|---|
| CardShell | a titled card | the hero, the five steps of "How it fits together", the three cards that open Engine, Test runs and Markets, each layer and each part (Overview); the header card, the four columns and each stage box (Engine); a run's pane (Test runs); a segment row (Call detail sheet) |
| ItemRow | one line of a list; picking it opens its sheet | the three checks and the map's statements (Overview); a case (Test runs); a market and a prediction (Markets); the four views (More) |
| FieldRow | label: value | built on / built on by; a test question's result; a market's bars; every "In technical terms" table |
| Chip | one status word | a stage's answer word ("passed", "stopped it", "use a tool"); took / kept; each test question's square; a market's "not tested yet" |
| Metric | one number and its label, drawn only from an answered read (L4) | took the correction, kept it after a restart, model cost (Test runs) |
| StateBlock | the area a read fills, in one state: loading, populated, empty, error, not published here (L2, L3) | the case grid; the market list; the Engine when a run's full text is not published; a test question's record |
| Sheet | the panel for the picked item | every tab. On a wide screen it opens beside the view when something is picked (default 400 px; drag the divider to resize, the width is kept in this browser; Close folds it to a 48 px rail, which opens it again). On a phone it is a bottom sheet that slides up on a pick and closes with Close, a tap outside or a swipe down |
| Document | long or technical text, closed by default | "In technical terms", "The message", what a step was shown (one per source), "How the engine works", the glossary, "About this page" |
| Action | a control; a disabled one says why, or it is absent (L5) | Previous / Next, "Open your own run", "Call detail", each part's Code and Website links, ciris.ai and the Web4 paper, the Engine's step strip on a phone, the sheet's Close and rail |
| Choice | one question with set answers | run, case, message, step (Engine); run and "compare with" (Test runs) |
| GraphView | a drawn graph | the case grid, the Engine's arrows (the picked box only), and the four views under More (holon-draw) |
| Media | a picture, never bare (L10): alt text, a caption and its origin are required, or it is not drawn | the two app screenshots in the Overview's hero (Interact.png, LayerFamily.png), hotlinked from cirisai.github.io/CIRISClient/shots/, not copied here |

The look is the client's (its site and app screens): warm off-white, teal, rose and ochre, system type, quiet borders;
dark follows the reader's system setting. The four drawn views under More keep their dark canvas.

Three depths, the same way everywhere: (1) the screen's one-line answers, (2) the picked item's sheet, (3) closed
Documents inside it. Stage labels follow Eric's terms (evaluators, judges) and the app's short pipeline labels.

## The views

The header has five tabs: Overview, Engine, Test runs, Markets, More.

1. **Overview**, a landing page that explains itself without a pick. The hero: the product sentence, verbatim
   ("secure" links to ciris.ai/crypto-agility, "private" to ciris.ai/contextual-integrity), one line on what this
   site shows, ciris.ai and the Web4 paper, and two of the client's own screenshots with captions. "How it fits
   together": five steps (you install the app; it runs your node; your agent runs on top of it; everything it does is
   signed and can be checked; this site shows the checking) and three cards that open Engine, Test runs and Markets.
   "The five layers": Client; Agent on top of Server; Leviculum and Edge; Kernel and Persist; Constitution (the
   specification, not code) and Verify, each layer a band with its colour, each part a card with a mark, its one-line
   role, one or two sentences of context, its GitHub link and its website where one answered 200 on 2026-12-05
   (Client, Agent, Server, Edge, Kernel, Persist; Leviculum, Constitution and Verify have none; Holon's site is linked
   from the map). A part's sheet: what it is built on and by (as each repo's build files declare:
   Client→Server, Agent→Server, Server→Edge/Persist/Verify, Edge→Leviculum/Persist/Verify, Persist→Kernel/Verify),
   and the map's `eco.*` statement in "In technical terms"; the parts it is built on are marked in place. "How it is
   checked" and "The detailed map" are closed Documents. No release version or date outside a Document.
2. **Engine.** Run, case, message and step pickers; one sentence of what happened and the draft trail ("Draft 1
   stopped by the faithfulness judge → Draft 2 passed"); then four columns: evaluators (rules, ethics), drafter
   (drafter, second look), judges (faithfulness, rule, record, voice), what happened (result, task review). A box is
   a name, one Chip and one line. Its sheet: what it answered; what it was shown (one closed Document per source, with
   its length); what it was not shown (from `context_policy.yaml` at the pin); its instructions; the model's full
   answer; Call detail. Arrows (the manifests' `output_of`) are drawn for the picked box only. ◀ ▶ and the arrow keys
   step through the steps, then the messages. On a phone: one stage column at a time, a strip of the four stages
   above it (tap one, or swipe the board), and the four pickers folded into one "Change message" row. For a summary-only run the Engine says the full text is not published
   here and offers "Open your own run".
3. **Test runs.** Took the correction, kept it after a restart and model cost as Metrics, "one run of one agent version
   on one model", the legend, then one row per case: took / kept and a square per test question in three groups
   (before the correction, after it, after a restart). A case's sheet lists its test questions; a test question's
   sheet shows the message and the reply from the published record (or "not published here"). "Open your own run" (a
   closed Document) holds the folder and file pickers and "compare with".
4. **Markets.** One row per pinned contract: its title and one status Chip. A market's sheet: the question, what
   CIRIS predicts here (the predictions, each opening its statement), the link to its page on ai-safety-claims.com,
   and closed Documents for who sees what, what a yes needs, the bars, the background and the contract.
5. **More.** What each step may see (the policy grid), Shipped texts (the pack, each file fetched from GitHub with its
   sha256 checked), The map (every statement with the holonc answer) and Call detail (every model call of a message,
   with its manifest, digests, verdict and response), each a GraphView drawn with holon-draw.

## The check

`check_explorer.py` states its pass conditions P1 to P15 in its header. P1 to P8: no console error or failed request;
every view non-blank; the Overview lists the nine parts and three checks, opens the Server with its repo link, and
shows no "3.0", "0.6" or "candidate", holds the product sentence with its links, a GitHub link per part, a website link
exactly for the six sites that answered 200, and at least two app screenshots that loaded; every contract listed with its ai-safety-claims.com link; the published data
public only, and traces only for the runs `sources.json` publishes; the browser's digest recomputation on an opened run
equal to `check_section8.py`'s; a test question, message and judging call of the opened run open with a segment
resolved to a shipped string fetched from GitHub; the policy overlay, a map statement and a shipped text (fetched from
GitHub, sha256 checked) open. P9: the Engine fills every stage box for at least one step of each run with published
traces, with that message's digests recomputing; each summary-only run draws its cases and says "not published here"
in the Engine and in a test question's sheet. P10: a published test question shows its text and reply. P11: the page's
own words hold no raw trace member name, no glossary original and no "reader" as a stage name. P12: the page is built
from its blocks only. P13: on each tab's first screen at 1440x900 nothing is clipped, the sheet is folded to its rail,
and the visible words are within Overview 450, Engine 150, Test runs 120, Markets 250, More 80; at 390x844 and 360x780
the tabs are a fixed bottom bar, the view spans the screen, the sheet is closed, every control is at least 44x44 px, the
bottom sheet opens on a pick and closes by Close and by a swipe, and the Engine shows one stage at a time with its
strip and swipe and a closed "Change message" row. P14: every `?view=` deep link lands in the layout of a tab click at
1440x900 and 1920x1080; the divider drags (120 px) and the width survives a reload; Close folds to the rail and the
rail opens it. P15: on a phone nothing is told only on hover: every title is in its element's own text or in the sheet
of what it belongs to. Without `--open-run`, P6 and P7 are reported SKIPPED, not passed.

**Words.** The page uses plain terms; the glossary (a Document in "About this page") lists each with the
project's own term: evaluators (DMA), ethics evaluator (PDMA), rules evaluator (IDMA), drafter (ASPDMA), second look
(second pass), task review (tkaspdma), judges (conscience shards: voice, faithfulness, rule, record judge), authoriser
(WA), signed change (amendment), ethics text (accord), what a step was shown / item (context manifest / segment),
record (trace), test question (probe), took the correction / kept it after restart (uptake / persistence), the map
(HSL register), prediction (stake), version (cut). Original terms stay in toggles, data and file names.

Last local result (2026-12-05, page and data as in the working tree, agent ed1d7ac92, real GPU Chrome): all fifteen
hold. P6 on the smoke run 47566449980 opened from disk (1094 calls, 2313 call digests compared, 0 failures, equal to
`check_section8.py`); P9 found a step with all eight boxes filled in the smoke run (ac-04, digests 25/25), and both
summary-only arms say "not published here"; P13 first-screen words: Overview 436 (limit 450), Engine 124 (150), Test
runs 97 (120), Markets 149 (250), More 61 (80); the phone checks hold at 390x844 and 360x780; P14: ten deep links
equal to tab clicks, the divider 400 → 520 px and 520 after a reload; P15: 21 titles checked. Data 33.2 MB (the smoke
run's traces 29.5 MB; the arms are summaries). Build peak memory 423 MB.
