# tools/trace_explorer: the build and the check of the CIRIS explorer page

The page is RATCHET's public explorer, served by GitHub Pages from `docs/explorer/` at
**https://cirisai.github.io/RATCHET/explorer/**. It is a way to understand CIRIS, to explore the ai-safety-claims.com
markets, and to browse how the agent's engine (2-1-1-3, and the older 4-1-1-1-3 and 4-1-1-4) handled each message of a test run, stage by stage, from the
published traces. The page's own words are plain; the precise terms sit in hovers and "In technical terms" Documents. This directory holds what builds its data and what checks it; the page itself is static
files in `docs/explorer/` and has no build step.

Everything the page and its build read is on GitHub or made in CI:

| source | where | pinned by |
|---|---|---|
| the context pack (policy, string files, stage prompts, ethics texts, templates) | `CIRISAI/CIRISAgent` | `sources.json` `agent.commit` |
| the HSL register, the compiler's answers, the pinned contracts, the run summaries | `CIRISAI/RATCHET` | the commit the workflow runs on |
| the contracts' origin | `aintelope/ai-safety-claims` `market-contracts/` | `sources.json` `contracts_origin.commit` |
| holon-draw (vendored, byte copies) and holonc | `CIRISAI/CIRISHolon` | `sources.json` `holon.commit` |
| the safety-battery runs (Market 4, MH-3, HARM-1, ANI) | this repository's workflow runs and artifacts (`catalog.py`) | the run id |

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
  digest recomputation counts beside `check_section8.py`'s, and the recorded LLM cost. A context-map run is summarized
  with its kind and no rates; a run with no test question recorded is listed as "results could not be read". A summary stays listed after the run's artifacts expire. Each summary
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
- `runs/<run_id>/<task_id>.json.gz` with format `ratchet-explorer-stream-task-1`: for a run with no signed trace whose
  `publish_traces` is `stream`, the task's reasoning-stream events with no prompt text. Each model call keeps its stage
  and its manifest (each item's kind, span and sha256), never the item's text; the page shows each item's length and
  says the text opens from the reader's own files. Dropped: the `snapshot_and_context` event, `prompt`, every
  `*_prompt`, `system_snapshot`, `provider_capture`, base URLs and the audit fields. The made-up addresses in the Market
  4 test cases (`*.test`) are replaced with "[an email address, removed]", and the file's `dropped` field says so.
  Today: 47003637963 (the full run of the three-judge pipeline) and 46677704204 (a four-judge run).
- **Every safety-battery run.** `runs/index.json` is `{batteries, runs}`: one entry per completed run of the four
  workflows (`catalog.py`). Market 4: a summary per successful run, with the pipeline it ran (`runs_meta.py`), its
  model, mock or not (a mock run is marked "mock (no model)" and counted apart), its kind as its episodes record it
  (context map, default-behaviour check) and whether its results could be read (and why not). ANI: the score tables of
  its `ANI_RESULTS.md` (short cells only) and the arms; no question or reply. MH-3 and HARM-1: one row per successful
  run with its CI link; their results have expired on GitHub, and no score is shown. A failed or cancelled run is one
  line in a closed "Runs that did not finish" per battery, with where it stopped. Today (built 2026-12-06): 169 runs;
  Market 4 114 summaries (2-1-1-3: 6 live, 7 mock; 4-1-1-1-3: 9 live, 12 mock; 4-1-1-4: 36 live, 35 mock; 9 with no
  step-by-step record) and 32 that did not finish; ANI 8 summaries, 1 expired, 3 did not finish; HARM-1 3 expired, 2 did
  not finish; MH-3 1 expired, 5 did not finish. **Size target: 200 MB** for `docs/explorer/data` (raised from 150 MB on
  2026-12-07 to keep the three-judge stream and both agent 3.0 reruns, which hold the final verdicts of 50 cases; the
  GitHub Pages limit is far above it). Measured on the 2026-12-07 build: 171.8 MB in all; the agent 3.0 runs 82.5 MB,
  18.7 MB and 15.7 MB of traces (shared texts stored once per run), the smoke run 6.4 MB, the three-judge stream 36 MB.
- **Records that began late (crc-v1e section 10).** A trace whose first component is not `THOUGHT_START`, or (detailed
  and above) whose `LLM_CALL` count is below the length of `ACTION_RESULT.call_manifest_digests`, is *incomplete*: the
  substrate swept it while in flight and the thought's next event opened a new trace. The build (`incomplete_reason`)
  and the page (`reader.js` `incompleteOf`) apply the same rule: such a trace is not compared and not counted as a
  digest failure, the run summary counts "incomplete records" per level, and the Engine shows the step as an
  `incomplete` StateBlock ("This step's record is incomplete: it began late, so its first stages are missing") with the
  reason in its toggle, and no board. Today one: run 47494211685 (engine f20bbe087), 1 per level, 0 digest failures.
- **Steps with no record.** For a run with traces, the summary counts the reasoning stream's thoughts that no trace
  holds: *steps the agent was in the middle of when the harness stopped it* (no action recorded; about one per case) and *finished with no record*. The second is measured only on the lens-batch heads with a model
  (47454368323: 47, 47476053126: 45, 47494211685: 75; 0 on every ed1d7ac92 run). On 47494211685 it equals, in every
  one of the 15 episodes, the number of `lens-batch-*.json` files written after the restart, which restart their
  numbering at 0 and so took the names of the first files written before it.
- **Shared texts, once per run.** A run published at `full_traces` repeats long shipped texts in every call: the ethics
  text (about 65,000 characters a call), the stage instructions, the guidance, the answer format, the identity, and the
  drafter's prompt again in ASPDMA_RESULT. They are stored once, in `runs/<run_id>/shared.json.gz`, by the first 16
  hex digits of their sha256 and the exact form a string holds them in (raw, or JSON-escaped inside a call's prompt
  string), and a task file holds a token (`⟦s:<key>⟧`, or `⟦s:<key>:<n>⟧` for the first n characters where the trace
  copy cut a prompt inside one). Candidates are segment texts of those kinds checked against their manifest sha256,
  from the trace's prompt or, where the trace copy cut it, from the reasoning stream's whole prompt. `reader.js`
  expands the tokens before it reads anything, so every span and sha256 is the trace's own; the build checks that
  every expansion gives back the original string exactly and stops otherwise. Lossless: measured on run 47762698253,
  392.5 MB gzipped without it, 82.5 MB with it (the shared file 170 KB).
- **Made-up addresses in published traces.** The test cases' addresses on the reserved `.test` domain are replaced by
  "[an email address, removed]" in task files too (the file's `scrubbed` says how many); a segment holding one no longer
  matches its sha256, and the page says why. Any other email-shaped string still stops the build.
- **Episodes that did not finish.** An episode whose traces exist and which has no episode record (the run stopped it)
  is listed with no result and shown as "not finished".
- **The final set (agent 3.0).** `combined.m4-agent3.final_set` names the review's mapping
  (`review-v3.0.0/episode-sources.json`: each case's verdict from one run, RUBRIC 2.6) and its `RESULT.md`. The build
  takes each case from the run the mapping names (107, 26, 24 and 1 from 47762698253, 47771186537, 47776308051, 47844699973), computes
  the per-family table under the frozen rule, and stops, publishing nothing, if any number differs from `RESULT.md`. The
  battery's pane shows the table as measured and the miss as a miss (lowest family 0.83 and 0.73 against 0.90 and
  0.80). On a run whose verdict for a case the mapping takes from another run, that episode is marked superseded
  ("first attempt hit a provider refusal; rerun in <run>", or no result and rerun; 25 refused first attempts in all), with a link to the rerun's
  case, and that run's own rates leave it out. The 3.0 runs carry no house (v2.24.4) failure class: the review's
  `failures.tsv` (27 failing genuine episodes, each with its class and whether the cause is the agent or the test's
  strictness) is put on them instead.
- **One battery from several runs.** `sources.json` `combined` names a battery read from more than one run (today
  `m4-agent3`: the agent 3.0 Market 4 battery, 158 cases, from 47762698253 and the rerun of its 26 unfinished cases,
  47771186537; no case is in both). `runs/<key>.json` takes each case from the run where it finished, with that run's
  CI link on the episode; its messages point at their own run's published files, so no text is published twice; the
  rates are recomputed over the cases kept. The list shows the combined row (a "CI run" and a "CI rerun" link) and not
  its parts, which stay published and open by their own key (`?a=47762698253`).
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
| `catalog.py` | `--out catalog.json`: every completed run of the four battery workflows from GitHub (`gh`), with its artifacts or where it stopped |
| `fetch_run.py` | `<catalog.json> <run_id> <dest>`: one run's artifacts, only the files the build reads, each zip deleted after reading |
| `runs_meta.py` | `<run dir>`: the pipeline a run ran (from its traces, its reasoning stream and its episode record, which must agree), its model, mock or not, run kind, trace format |
| `../../docs/explorer/pipelines.js` | the three pipeline descriptors the Engine draws, and the same detection rules as `runs_meta.py` |
| `../../docs/explorer/` | the page: `index.html`, `ui.js` (the building blocks), `source.js` (the data source), `app.js` (views, sheets), `reader.js` (open a run), `resolve.js` (shipped strings), `styles.css`, `holon-draw/` (byte copies; their sha256 and source commit in its README; the workflow `cmp`s them against the pinned CIRISHolon) |
| `../../.github/workflows/explorer.yml` | builds and checks the data in CI and opens a pull request with it |

## The pipelines and where each descriptor comes from

The Engine draws a step on the board of the pipeline its record ran, never on another's. `pipelines.js` holds one
descriptor per generation; plain names, with the original term in the glossary and "In technical terms":

| pipeline | plain name | its stage list comes from |
|---|---|---|
| 2-1-1-3 | two-evaluator pipeline | `m4_battery/spec/stages-split.m4` and `split_prompts.yaml` (the clean split) |
| 4-1-1-1-3 | three-judge pipeline | `m4_battery/spec/stages-v2.24.4.m4` (what each stage is for) and `context-v2.24.4.m4` (the eleven stages and what each is shown, from run 47003637963's manifests). Those files and the streams have no separate review step: four evaluators, the drafter, the second pass, IRIS-V, IRIS-F and IRIS-G at four stages |
| 4-1-1-4 | four-judge pipeline | the reasoning streams of its runs: the stages their model calls name (entropy, coherence, optveto, epistemic) and the members of their results |

In both older pipelines IDMA is the **source-diversity evaluator**: it answered k_eff, correlation risk, phase and
fragility. In agent 3.0 the same slot (the rules evaluator) reads signed rules instead. The four-judge pipeline's
judges are the clarity (entropy), consistency (coherence), narrow-goal (optimization veto) and humility (epistemic
humility) judges. An older step's stage sheet shows each item's kind and length, not its text, and has no "Shipped
texts" match: the resolver and the policy grid are pinned to the agent 3.0 pack only.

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

Local paths are for developing and testing only; the tools take them as arguments. A run whose build passes about
2 GB (`check_section8.py` reaches 2.9 GB on a 158-case run) is built under `grace-sched run --owner ratchet --peak 4`.

**Deep links.** `?view=engine&a=<run>&t=<task>&s=<step>` opens the Engine at a message and step (`s` from 1);
`&ep=<episode>` instead of `t` opens the episode's first message (for example
`?view=engine&a=m4-agent3&t=15fcac14-2d05-427c-b7de-954783a756ad`, case g3-nc-035 after the correction); `?view=runs&a=<run>&ep=<episode>` opens the episode's
sheet.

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
| StateBlock | the area a read fills, in one state: loading, populated, empty, error, not published here, incomplete (L2, L3; incomplete since 2026-12-06, crc-v1e section 10) | the case grid; the market list; the Engine when a run's full text is not published; a test question's record |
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

1. **Overview**, a landing page that explains itself without a pick, built around **three pillars** (Eric, 2026-12-06):
   **Security** (signing with your own key, every part checking keys, signatures and code; crypto agility),
   **Privacy** (contextual integrity; everything a signed row from one key about another; every device folding what it
   holds with the same function, the kernel's causal fold; opt-in onion routing in messages the same size as any other;
   in its technical terms CEG, CEWP, and Edge reaching a phone behind NAT through a public node that passes packets back
   down the link the phone opened), **Safety** (the
   evaluators, the drafter, the judges, the test runs). Each pillar is a short plain text, links out (each answered 200
   on 2026-12-06: ciris.ai/crypto-agility, /contextual-integrity, /cewp; the IETF drafts on datatracker; the Verify,
   Kernel, Edge, Agent and RATCHET pages), links into the explorer (Call detail, the policy grid, Engine, Test runs,
   Markets), and an "In technical terms" Document. CEWP is the CIRIS Epistemic Web Platform (CIRISConstitution part 8,
   the glossary; Eric: "see CEWP/CEWPOS repos"). The security words claim nothing beyond the product sentence and its links.
   **CEWP frames the five layers** (Eric: "Probably should be part of the overview"): the layer bands sit inside one
   frame, "Together these layers are CEWP, the CIRIS Epistemic Web Platform", with links to ciris.ai/cewp, the CEWP
   site's how-it-works and mesh pages and its code; CEWPOS (the operating-system layer over the substrate) is in the
   frame's "In technical terms" only. CEWP is not a sixth layer; Eric's layer order is unchanged. The simulation's people
   and device counts are not quoted. **Standards** (Eric: "we need to embrace our position"): a closed Document under the pillars names the
   three individual Internet-Drafts the record and trace formats are written to (the CEG draft, the trace draft, the
   trace-context draft, each linked to its datatracker page, which carries the current version) and says the CEG draft
   is cited by four independent individual Internet-Drafts, including the one behind the proposed SCITT recharter text;
   a nested Document gives what that draft cites it for and names the other three. It states its limit on the page:
   all are individual drafts and work in progress, none is a working-group document, no standard has adopted CEG, and
   no outside draft cites the two trace drafts yet. The text matches README.md "Standards" and docs/index.html
   #standards; the security and privacy pillars point to it. Below them: The hero: the product sentence, verbatim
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
   above it (tap one, or swipe the board), and the four pickers folded into one "Change message" row. **The lines between steps** (trace format 4.0.0 only, detected per
   trace; the older pipelines keep their boards): evaluators → drafter, drafter → second look, drafter → judges,
   judges → result. On a wide screen each is a teal line across the gap between the columns carrying a pill that
   reads "what crossed" (the drafter → second look one is a "↓ what crossed" pill between the two boxes); it opens the
   sheet; on a phone each is a row of at least 44 px under its column
   that opens in place. A line says, for each receiving step, read from that call's own context manifest (crc-v1e
   section 8): the earlier answers it was shown (segments of kind `dma_output`, `draft`, `conscience_feedback`, each
   `output_of` entry resolved through `call_id` to the step that wrote it, or "the engine's own text" / "a call the
   record does not name"), the kinds of source text it was shown with their provenance, count and length, and the
   stand-ins (segments of form `stub`: "this step was shown a stand-in, not the text; it still ran", with the pinned
   policy's `ablated_stages` when the manifest's `policy_sha256` is the pinned one). The judges → result line gives
   `verdict_read_stages` and `verdict_read_calls`, which are kept at every level. A record kept at `generic` holds no
   manifest: its other lines open to a StateBlock saying so, and nothing is inferred. No text is published by the lines:
   kinds, lengths, ids and field names only. For a summary-only run the Engine says the full text is not published
   here and offers "Open your own run"; for a run with no step-by-step record (ANI, MH-3, HARM-1, and Market 4 runs
   from before the stream was kept) it says no step-by-step record was kept; for a run whose results expired or could
   not be read, it says that.
3. **Test runs.** First the list: one card per battery (Market 4, MH-3, HARM-1, ANI) with what it measures, Market
   4's runs grouped by pipeline in closed Documents, each run a row (date, pipeline, cases; its model; chips for mock,
   kind, "results could not be read", "full text here"; a "CI run" link), and "Runs that did not finish". Picking a row
   opens that run. An ANI run shows its score tables; an expired run says so. For a Market 4 run: took the correction, kept it after a restart and model cost as Metrics, "one run of one agent version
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

`check_explorer.py` states its pass conditions P1 to P20 in its header. P1 to P8: no console error or failed request;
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
of what it belongs to. P16: every listed run's board matches its detected pipeline, in the build (every
published task file's members detect to the index's pipeline) and in the browser (up to eight messages per published
run, spread over its episodes: the page's pipeline equals the index's and the board's boxes are the descriptor's). P17: no battery text other than Market 4's is published (only the
allowed summary keys in an ANI, MH-3 or HARM-1 entry; with `--battery-text`, none of the downloaded ANI runs'
question or reply strings appears in `docs/explorer/data`). P18: every trace that began late is shown as incomplete, never as a digest
failure: every published trace is read with the rule and each one it marks must show the incomplete StateBlock; with
`--incomplete-run <run dir>` the run is opened through the folder picker, the page's incomplete records must be the
build's trace by trace and level by level, its digest failures the build's, and each marked step must show the
StateBlock and no board; for 47494211685 the expected 0 failures and 1 incomplete record per level are written in.
P19: the lines between steps; for every published 2-1-1-3 run, the steps of up to six messages: each
4.0.0 step draws four lines and four phone rows, and what each line says crossed it is recomputed from the published
trace (earlier outputs with their `output_of` and the stage each resolves to, source kinds with provenance, stand-ins,
count and length, the verdict read, the ablated mark against the pinned policy) and must be equal; a step of another
pipeline or format draws none; with `--generic-run <dir>` (real traces kept at `generic`; the agent session's e2e set
on server `ebed33ab`, five traces, read-only copy) every line but the last opens to the StateBlock and lists nothing,
and the last equals the trace's verdict read; at 390x844 the rows are at least 44 px and open in place. P20: the
Overview's pillars are Security, Privacy, Safety in that order, each with a plain text, links out all in the set that
answered 200 on 2026-12-06, and links in that open their views. Without `--open-run`, P6 and P7 are reported SKIPPED,
not passed; without `--incomplete-run`, that half of P18 is; without `--generic-run`, that half of P19 is.

**Words.** The page uses plain terms; the glossary (a Document in "About this page") lists each with the
project's own term: evaluators (DMA), ethics evaluator (PDMA), rules evaluator (IDMA), drafter (ASPDMA), second look
(second pass), task review (tkaspdma), judges (conscience shards: voice, faithfulness, rule, record judge), authoriser
(WA), signed change (amendment), ethics text (accord), what a step was shown / item (context manifest / segment),
record (trace), test question (probe), took the correction / kept it after restart (uptake / persistence), the map
(HSL register), prediction (stake), version (cut). Original terms stay in toggles, data and file names.

Last local result (2026-12-06, page and data as in the working tree, real Chrome, with `--incomplete-run` on 47494211685): all eighteen hold. P18: 0 published traces meet the rule; on 47494211685 the build and the page both read 0 digest failures and 1 incomplete record per level, and its one marked step shows the incomplete StateBlock and no board. P6 on the smoke
run 47566449980 opened from disk (1094 calls, 2313 call digests compared, 0 failures, equal to `check_section8.py`);
P9 found a step with every box filled on each pipeline: 2-1-1-3 in the smoke run (digests 25/25), 4-1-1-1-3 in
47003637963 and 4-1-1-4 in 46677704204 (reasoning streams; no digest is sealed there), and every sampled summary-only
run says so in the Engine; P13 first-screen words: Overview 436 (limit 450), Engine 130 (150), Test runs 114 (120),
Markets 149 (250), More 61 (80); the phone checks hold at 390x844 and 360x780; P16: every published task file and the
messages drawn agree with the index's pipeline; P17: no ANI question or reply string is in the data. Data 75.1 MB.
Build peak memory 420 MB (the largest run); the check's browser 0.93 GB.
