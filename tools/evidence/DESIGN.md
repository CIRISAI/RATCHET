# Evidence chains: design (second version)

The first version read the 9 `holon:claim` rows of `standard/rows/claims.json`. The research lead
corrected that on 2026-12-18. The statements to present are the ones CIRISStudy harvested from this
repository. This design replaces the first. The tool is `tools/evidence/chains.mjs`, in Node with no
dependencies. It reads a Study store and a CIRISHolon tree, and writes nothing into either.

## What it reads

The tool reads only what CIRISStudy's formats define: records of `ciris/study/0`, and the store of
`ciris/study-store/0` (`records/`, `experiments/`, `files.jsonl`, `rows.jsonl`, `waiting.jsonl`). It
also reads a field's code-written tables where they are present: `traced.tsv`, `bank.tsv`,
`questions.json`, `source.json`, and the harness's `disputed.tsv` lists. Anything true of CIRISHolon
only goes in `tools/evidence/config.json`, never in the code: the stores to read (`holon` and
`holon-documents`), the task-id pattern inside a use's `task`, the milestone to show first (M4) and
its plan order (`brief/M4.json`), the four lists still disputed, and `standard/rows/claims.json`.

Counted at CIRISStudy `77074cf`, store read from CIRISHolon `fd430a56`:

- `holon`: 6,062 records. These are 3,833 statements (2,942 measured, 891 open, none proved, all
  `reported`), 1,157 comparisons, 839 links and 233 uses. It also holds 5,829 unsigned rows, 233
  waiting rows ("no method yet", all of them uses), 2,965 files and 289 experiments.
- `holon-documents`: 125 statements and 134 uses, from 20 papers and notes.
- Every statement has exactly one `run` ground (its experiment record, by digest) and one `source`
  ground (a line of a report at `fd430a56`). Every statement also carries `found` and `harvested`.

## What the records mean, and what the tool never says

- A **statement** says what a report says, with its quote. It does not say that it is so.
- A **use** says where to read for a task (premise, test, limit, lesson, background). It is not a
  finding.
- **`met`** says the result is what the sealed rule expected. It never says the claim is true. The
  readers leaned toward met (brief/README.md, "What is weak"), so every met count is printed as "at
  most".
- Nothing here says a question is answered. Whether a record still stands is worked out each run. The
  tool follows `rests_on` grounds and any recant or withdraw rows. None exist today, and the tool
  says so.
- Every statement carries `harvested`. The tool prints "harvested <day>, after the result of
  <found>". It never calls a statement a prediction. Only a comparison sealed `before` is a rule
  staked before its result.
- The tool prints no content from any file in the tree: only paths, digests and the records' own
  text. Here `sealed.tsv` records plan-before-report order, not blind contents. A record marked
  sealed is shown as sealed and is never opened.

## What a chain is

A chain runs: question (a task) → use (role, why) → statement (says, when, found, harvested,
strength, kind) → its comparisons (rule, expected, sealed before/after/unknown, met/missed/unclear
or the verdict where no answer was favoured, runs planned and finished) → links with statements of
other experiments (repeats, supports and tests on one side; qualifies, corrects and contradicts on
the other) → evidence by digest.

The evidence step covers these files:
- the experiment record, which must hash as named;
- the report at the source line, and the plans and stake files by digest, rehashed in the tree;
- whether the numbers on the statement's line were found in a kept file (`traced.tsv`; a match is
  firm when its chance is at most 0.05, or when it shares words);
- whether the experiment was run again (`experiments/ID.json`, `rerun`);
- which of the seven things `bank.tsv` finds;
- whether a `holon:claim` row in `claims.json` cites the same report. This is noted only, as one
  more kind of ground.

## The ordering rule

Lexicographic, with no weights. These keys are the lead's seven, with two the format adds, at
places tested against the data:

1. Nothing about it waits for a person: no comparison, link or tie of it is in the disputed lists.
   This is HARVEST: "an objection that nobody has checked holds the statement back".
2. No statement of another experiment corrects or contradicts it.
3. Its strength: proved, then measured, then open, then wager.
4. A comparison of its own rule is sealed before and met.
5. The experiment was run again and still holds.
6. A statement of a different experiment repeats it, supports it or tests it.
7. Every number on its line was found firmly in a kept file.
8. Every evidence digest it names matches the tree today.
9. Its use role for the task shown: premise or test, then limit, then lesson, then background, then
   no use.

Ties go to more agreeing links, then id. On the data, key 1 leaves 3,554 of 3,958 statements. Key 2
leaves 3,948 and key 3 leaves 3,013 measured. Key 4 is met by 661 and key 6 by 829. Keys 1 to 4 and
6 together are met by 144. Each chain prints its keys in words.

Shown beside each chain, never hidden: missed rules, qualifies, corrects and contradicts links,
disputed items, comparisons sealed after or unknown, and numbers not found.

## Latest state and freshness

The header gives:
- the CIRISStudy commit, the tree's commit, and the commit the store was read at;
- the latest `harvested` day;
- the digest counts: matching, changed and missing.

Reports in the tree that match `source.json`'s report patterns, and are absent from the store's
experiments or differ from their `report_sha256`, are listed as "not harvested yet". None of them is
given a chain.

## Output

The first screen goes by milestone, then by task: M4's 35 in plan order first. Each task gets one
line: what is on record (uses by role, statements, rules on its path, met at most, missed, waiting).
Under it go its two strongest chains, one line each, and the main thing against it or owed. A task
with nothing says so.

- `--all`: every milestone.
- `--task <id>`: full chains for one task.
- `--question <id>`: the same, by the id a question has in the store.
- `--json`: everything.
- `--html <out>`: one self-contained page, expandable per task and per chain, with a filter, in light
  and dark, readable on a phone.

`tools/evidence/test.mjs` runs on a small fixture store. It checks:
- a resolved chain;
- a missing file and a changed file;
- a disputed item;
- a harvested statement never shown as a prediction;
- `met` shown as "at most";
- the order;
- a report not harvested yet.

## The blueprint appendices (`--appendix PAPER.md`)

A paper states its results in ordinary notation, numbered, each with a status mark (✓ proved and checked, ◇ computed,
○ open with its test) and one marker comment after its heading, `<!-- {#thm:2.3} lean: Module.name, ...; run: results
or stake; stake: frozen stake; uses: labels; test: words -->`. The body then names no file and no declaration. The view
(`tools/evidence/appendix.mjs`, called from `graph.mjs`) prints four appendices in markdown, headed by the commit the
tables were generated at: F (each declaration, its module, proved or owed as read from the tree, axioms as the audit
pins them), C (stake, freeze commit, instrument and digest, results and digest, reproduction command), P (each cited
stake, frozen when and at which commit, read or unread; sealed stakes by title only, never opened past their head) and
D (the results each result uses: stated, cited in its Lean code, named on its stake's witness line, or reached through
the evidence graph). The rules are printed in `APPENDIX_RULES`; `bodyCounts` counts the body's results and any Lean name
or path left in its prose.
