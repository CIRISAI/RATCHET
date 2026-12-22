# study/

CIRISStudy's process and tools as RATCHET uses them. Brought in on 2026-12-22 after issue #44. `PROCESS.md` at the root
is the process; this page says what is here, what was run, and what does not work yet.

| Here | What it is | From |
|---|---|---|
| `CHECKLIST.md` | one page of yes and no: before a freeze, during a run, after it | CIRISStudy `forward/CHECKLIST.md` at `287bbbbb`, byte for byte (sha-256 `b016a66b…c3ca82`) |
| `templates/` | a plan and a report that Study's reader accepts | written here; checked by `tools/study/check_stake.py` |
| `questions.json` | DRAFT: the tasks findings are tied to. One group so far, the milestone `RT` | written here; the lead decides what goes in |
| `milestones/REASONING_TIER.md` | DRAFT 2: the milestone for the reasoning tier on the walk | written here |
| `milestones/rt0_rerun/` | CIRISHolon's S5a kernel run again in a RATCHET container on 2026-12-22: the note and seven logs | written here |
| `forward/` | RATCHET's own Study records, one folder for each experiment | empty: no experiment has run under this process yet |
| `workflows/study-forward.js` | the eleven steps as a workflow in four stages (plan, run, conclude, learn) | CIRISHolon `study/workflows/` at `5c405b3f`, byte for byte (sha-256 `6004012f…d0dc7`). **Not run here.** It names `GANTT.md` tasks in its text |
| `../tools/study/` | `setup.sh` (Study beside this repository at a pinned commit), `check_stake.py`, `PIN` | written here |
| `../tools/evidence/` | the tools that read the records back: 26 Node modules, no dependencies | CIRISHolon at `5c405b3f`; three files changed (`tools/evidence/PROVENANCE.md`) |
| `../Audit/prereview_check.py` | checks a draft's own arithmetic before readers are asked | CIRISHolon at `5c405b3f`, byte for byte |

## What was run on 2026-12-22, and what it printed

All **measured**, on this repository at `8e3ae80b` with CIRISStudy at `287bbbbb`, Node 22.24.0 and Python 3.13.

- `python3 ../CIRISStudy/format/study.py check ../CIRISStudy/format/examples`: 28 records, 27 hold, 1 pending, 0 fail.
- `node tools/evidence/graph.mjs --no-write --tree . --counts`: 778 records in 51 experiments, 3,085 edges (345 links,
  115 comparisons). The three stores in issue #44's table sum to 778 statements.
- `--record kindscope.cal1.s0`: its run, its source line, and one comparison sealed before and met.
- `--falls torque.review.design.s9_2`: 0 records rest on it.
- `--orphans`: all 778 statements are tied to no task, because Study holds no use record for RATCHET.
- `--predictions`: 10 frozen plans under `experiments/kindscope/` with no report found by name, among them
  `PREREG_PATH2.md` and `PREREG_ABG1.md`, which `experiments/kindscope/HOLD.md` (at `8e05d076`; deleted 2026-12-22 when the hold was lifted) said are frozen and not scored; 1
  sealed plan (`PREREG_EXITG2.md`), listed from its head only. The list is by file name: a report under another name is
  missed.
- `retie.py against` on the three stores: the four statements issue #44 lists in 3a.
- `tools/study/check_stake.py` on the two templates: every line yes. With one answer changed to a word the plan does
  not list, `answer` reads NO. On `experiments/kindscope/PREREG_PATH2.md`: no stake block found.
- `node tools/evidence/test.mjs`: 81 of 81 pass. `python3 Audit/test_prereview_check.py`: passed, 21 checks, 13 planted
  bad drafts refused.

## What does not work on RATCHET yet

- **No RATCHET plan carries a stake block**, so `runs.mjs` finds no run and `bank.py` reads serves, rules and answer by
  pattern only. The templates are for the next plan.
- **The plan views** (`--path`, `--milestones`, `--goals`, the pictures) read a `GANTT.md` task table. RATCHET has none.
  `questions.json` feeds `--task` and `--orphans` only.
- **The Lean views and the paper views** (`--theorem` on names, `--lean-standing`, `--paper`, `--appendix`, `--owed`,
  `paper_land.mjs`) have CIRISHolon's Lean namespace and paper paths written into the code. Not adapted, not run.
- **The registration audit** (`Audit/prereg_audit.py` in CIRISHolon) was not brought: it reads CIRISHolon's mistake
  register and Lean folder. RATCHET's plans name misfits (`misfits: M-PLANT-OBS, KS-DIRECT-ONLY`) with no register file
  for an audit to read.
- **Use records, number tracing, and a folder in Study for RATCHET's forward records** each need a change in
  CIRISStudy, which is the research lead's call (issue #44, sections 5 and 7).
- **A shallow checkout gives wrong answers** about what was on record first. `tools/study/setup.sh` warns.
- The tool's tests fail one case if `TMPDIR` holds the digits `42` in its path: the test looks for a sealed value of 42
  in printed output, and the fixture's own path is printed.

## The layout the tools expect

CIRISStudy beside this repository (`../CIRISStudy`), which `tools/study/setup.sh` makes. `tools/evidence/config.json`
names the three stores and `study/questions.json` by paths relative to that layout.
