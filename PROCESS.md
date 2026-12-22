# PROCESS

How RATCHET finds things out, from 2026-12-22. One document for a person or an agent who has to run it. It is CIRISStudy's
`PROCESS.md` (the eleven steps) as RATCHET runs them, with RATCHET's own file names, labels and rules added. It follows
issue #44. CIRISHolon's `PROCESS.md` is the same process on that repository, and the incidents behind each added rule are
in CIRISStudy's `forward/PROCESS_FORWARD.md`.

Work frozen before 2026-12-22 stays as it is. This document governs plans drafted from that day on.

## 1. What it is for

Every piece of work serves Meta-Goal M-1: "Promote sustainable adaptive coherence enabling diverse sentient beings to
pursue flourishing." CIRISStudy holds RATCHET as one of its five missions, in three fields: Models (kindscope, the phone
engine), Conduct (the claims registry, TORQUE, conscience by model) and Agreement (N_eff, k_eff, the capacity rows).
Each piece of work answers a question in `study/questions.json` or an open issue, and says which.

## 2. The four labels

Every claim carries one: **proved**, **measured**, **open** or **wager** (`CIRISOntology/epistemology.md` §1). They are
Study's four strengths, word for word. Never round up. "Validated" is not a label. For *measured*, state the domain: which
run, which model, which machine. An identity is proved; computing it and comparing it with itself is not evidence.

## 3. The eleven steps

Who does each: **the agent** (the session running the work), **a reviewer** (a fresh agent that has not seen the plan, at
least one on a different model from the writer), **a second author or judge** (a separate session started outside the
repository, or a person), **the research lead** (the person who decides).

1. **Ask** (the research lead). What matters, what is wanted, what is not allowed, and whether to ask at all.
2. **Read** (the agent). Look up what is on record before planning: Study's three RATCHET stores, the proofs in `formal/`,
   and the corrections (`CCA_PAPER/CORRECTIONS_v3.md`). A harvested statement was written from its report after the fact;
   only a comparison marked `sealed: before` shows a rule that was on record before its result. Give credit by name.
   Check the artifact that produced a number, not the prose describing it.
3. **Stake** (the agent). Write the plan with every possible answer before any look. It opens with a stake block code can
   read (section 5). It answers the three relational rows: one thing or the set; which reader, kept or fresh; the joint
   measured or not. It says which label each possible result would carry.
4. **Attack, mend, freeze** (three reviewers, the agent, a fourth reviewer). Three adversarial reviews; a mend that
   answers every hole, with earlier drafts kept; an independent read of the mend that says "freeze"; a freeze commit that
   changes only the status lines.
5. **Build** (the agent and a second author). The instrument, and a second one made separately from a sheet that holds
   no value and does not state the rule under test. The two must agree. Where the instrument is a model used as a
   judge, the second instrument is a second judge or a person, and the judge's prompt is the sheet.
6. **Check** (code). Every gate has a planted fault it must catch, by an error in the thing it breaks. A timeout
   catches nothing.
7. **Run** (code). The planned runs, gates first. A red gate means no rule is read. A fault found now is fixed by an
   amendment, never by an edit.
8. **Score** (code). One answer for each rule, in the plan's own answer words, with the path of its evidence.
9. **Conclude** (a reviewer, then the agent). The run writes no headline. A reader on a different model reads the
   answers and writes the sentence people will quote. Each of the reader's claims is checked before it is applied.
10. **Rule** (the research lead). Tell people, try again or stop. Nobody votes on a fact.
11. **Learn** (the agent, then the research lead). Guess why something went wrong and test the guess.

It comes back to the research lead early if a run would take more than an hour, if a gate fails and nobody can see why, if
the result is not one of the answers written down, if anything would be paid for, or if anything would go public.

## 4. A registration's life

1. **Draft.** The plan, committed alone, before any code. Name it `PREREG_<NAME>.md` (Study's patterns find
   `PREREG_*.md`, `*_AMENDMENT_N.md` and `*_RESULTS.md`). Start from `study/templates/PREREG_TEMPLATE.md`.
2. **Check the block.** `python3 tools/study/check_stake.py PREREG_<NAME>.md`, then
   `python3 Audit/prereview_check.py PREREG_<NAME>.md` for the draft's own arithmetic.
3. **Three reviews**, by readers who have not seen the plan.
4. **Mend.** Every hole mapped to its fix. Earlier drafts stay on file unchanged.
5. **Independent read of the mend**: freeze, fix first, redraft or do not run. Anything but "freeze" goes back to 4.
6. **Freeze commit.** It changes only the title's mark, `status:` and `frozen at:`, and its message says what the
   readers found. `frozen at:` is the plan's own word and seals nothing: the seal is read from git history.
7. **Instrument**, then **gates with planted faults**.
8. **Second instrument or second judge**, from the sheet.
9. **Run**, gates first.
10. **Results**, named `<NAME>_RESULTS.md`, from `study/templates/RESULTS_TEMPLATE.md`: a line `rule.NAME: ANSWER` for
    each rule, the full 40-character commit it ran at, the command, and the times it started and ended.
    `python3 tools/study/check_stake.py PREREG_<NAME>.md <NAME>_RESULTS.md` checks them.
11. **Independent read of the result**, before any headline. A defect it finds that no gate covered becomes a gate.
12. **Records**: Study records in `study/forward/<experiment>/records/` (section 6).

**Amendments.** A change after the freeze is an amendment: committed alone, before any rerun, saying what had been seen.
Someone else answers one question about it: does it change what counts (a rule, an answer, a bar, an expected value, or
what a gate counts as caught)? If yes, its title says so and it goes to the research lead. A comparison scored on a rule
amended after a result is `sealed: after`, and is not a test of a prediction.

**Three things that keep a run readable by code** (issue #44, section 4):

- A frozen plan stays as it is. The block is for plans not yet frozen. For a plan frozen without one, the report still
  names each gate's answer in the plan's own words, with the commit, the command and the times.
- Keep the branch a plan was frozen on. Study reads the order of plan and result from every pushed branch. A plan landed
  on `master` in the same commit as its result shows no order there.
- Keep the files a report's numbers come from in the repository, beside the report.

## 5. The stake block

The first fenced block of a plan that has a `task:` line and a `rule.NAME.answers:` line:

```
task: RATCHET RT4 (or: issue #34, question 2)
experiment: area.name1
status: DRAFT
rule.MAIN.answers: MAIN-UP | MAIN-NONE | MAIN-DOWN
rule.CTRL.answers: CTRL-CAUGHT | CTRL-MISSED
expected: MAIN-NONE; CTRL-CAUGHT
chance.MAIN-UP: 0.15
chance.MAIN-NONE: 0.70
chance.MAIN-DOWN: 0.15
rule.CTRL.chance: missing: a planted fault, no chance is staked on it
runs: 3 seeds
rerun: python3 experiments/AREA/name1.py --seeds 3
frozen at: not frozen
```

Two answers or more for each rule, in capitals, and exactly one can come true. A chance for each answer, or `missing:`
with the reason. The reader is CIRISStudy's `harness/bank.py`; `tools/study/check_stake.py` calls it and adds no rule.

## 6. Records

After a run, CIRISStudy's checklist (`study/CHECKLIST.md`, a byte copy) asks for one statement for each rule's whole
result, one comparison for each rule, the links to older records, and the list of what needs another look. They go in
`study/forward/<experiment>/records/<id>.json`, with copies of the older records they stand on in `cited/`. The format is
CIRISStudy's `format/FORMAT.md`.

A record's words are never changed to fit what was found later: a correction is a new record. `holds` from the checker
says a record is well formed and its parts agree. It never says the claim is true.

## 7. The tools

`tools/study/setup.sh` puts CIRISStudy beside this repository at the commit `tools/study/PIN` names. Study's tools read
RATCHET and never write to it.

| Tool | Command (from the repository root) |
|---|---|
| Get Study at the pin (`--venv` for its environment) | `tools/study/setup.sh --venv` |
| A plan's stake block, and a report against it | `python3 tools/study/check_stake.py PLAN.md [REPORT.md]` |
| Pre-review check of a draft's own arithmetic | `python3 Audit/prereview_check.py DRAFT.md` |
| Study's record checker on new records | `python3 ../CIRISStudy/format/study.py check study/forward/EXPERIMENT/records --also ../CIRISStudy/fields/conduct/ratchet/store/records` |
| What needs another look if a record is taken back | `node tools/evidence/graph.mjs --no-write --tree . --falls RECORD_ID` |
| What is on record for a record, a file or a task | `node tools/evidence/graph.mjs --no-write --tree . --record ID` (also `--file`, `--digest`, `--task RT4`, `--orphans`, `--counts`) |
| Frozen plans with no report found, by name | `node tools/evidence/graph.mjs --no-write --tree . --predictions` |
| Statements another statement speaks against | `../CIRISStudy/harness/.venv/bin/python ../CIRISStudy/harness/retie.py against ../CIRISStudy/fields/models/ratchet ../CIRISStudy/fields/conduct/ratchet ../CIRISStudy/fields/agreement/ratchet` |
| The seven things a run needs to be banked, on a branch | issue #44, section 4, on a scratch copy only |
| The forward workflow (plan, run, conclude, learn) | `study/workflows/study-forward.js` |
| Tool tests | `TMPDIR=<a scratch folder> node tools/evidence/test.mjs` ; `python3 Audit/test_prereview_check.py` |

**Never run `gather.py` on a folder inside CIRISStudy.** Listing at another commit rewrites the store's experiment files,
and every record already there loses its row. Use a scratch copy.

`study/README.md` says what each tool was run on, what it printed, and what does not work on RATCHET yet.

## 8. What is the research lead's alone

Every paid run. Every freeze, until a standing approval is given for RATCHET (none is on record; CIRISHolon's of
2026-12-19 is CIRISHolon's). Anything pushed to CIRISStudy. Anything outward: an issue, a pull request or a message to
another project, a registration with an outside body, a publication. Which questions go in `study/questions.json`. A
ruling on a sealed plan, which stays unopened. A changed criterion, or a bar changed after a look.

## 9. Measurement rules that stay in force

The process adds to RATCHET's rules and replaces none of them. `CLAUDE.md` holds them: the measurement protocol for any ρ
read from the array (a shuffle null, repeated trials with an interval, the first run after idle discarded); the rules for
the Market 4 spec and its checks; the rules for trace schema 4 and the three locked projections; and the standing
instruction on labels.
