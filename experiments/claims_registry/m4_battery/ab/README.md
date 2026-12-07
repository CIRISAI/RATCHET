# Market 4 A/B: one proposed agent fix against the frozen cases

Runs the same cases, pins, model and seed on two engine commits through CI and writes a paired report. Try a
prompt-only change first with the single-call replay in `../shard_replay/`; come here for whole episodes.

```
python3 ab.py sets [-v]                    # each set's size and estimated cost
python3 ab.py run --base 5d98b3799 --cand <engine> --cand-harness <commit> --set fix-f [--repeats N]
python3 ab.py run --set fix-f --arm base=5d98b3799 --arm off=<engine>,harness=<commit> \
    --arm on=<engine>,harness=<commit>,env=CIRIS_VARIANT_GOVRULE_UNREAD_FAILS=1 --arm c2=<engine2>,harness=<commit2> --compare on:off
                                           # both print the plan and cost; add --yes to dispatch (paid: the owner's call)
python3 ab.py run --base 5d98b3799 --cand 5d98b3799 --set mock-pair --mock      # free, unscored: plumbing only
python3 ab.py adopt --base-run <id|dir>[,<rerun>] --cand-run <id|dir>[,<rerun>]  # or --arm name=<id|dir>[,<rerun>] ...
python3 -m pytest tests -q
```

An arm is an engine commit plus, optionally, `env=` (`CIRIS_VARIANT_*` variables set in every episode container) and
`research=<path>,<sha256>` (a research prompt-override manifest in the harness checkout: unsigned text, labelled
"not a run on a release"). Both need workflow inputs (`variant_env`, `research_manifest`) that are in the workflow
file here and not in tag `m4-workflow-v6`: point `pins.yaml` at a newer tag first. The first arm is the base.
Output: `runs/<name>/report-<arm>-vs-<base>.md` and `.json` for every arm (and each `--compare a:b`), with the
run manifests inside, and `state.json`. `runs/` is not committed.
## What is held equal
`pins.yaml` holds everything the arms share: workflow tag `m4-workflow-v6`, the public frozen cases (sha256
checked), model, provider order, seed, template, constraints file, `traces`, `amendment_field`, parallelism.
Arms differ in `engine_commit`, `harness_ref`, `variant_env` and `research_manifest` only, plus a constraints file an arm brings itself
(required if it changes `requirements.txt`). `ab.py` refuses any other difference before dispatch, checks each
run's manifest against what it sent, and checks the manifests against each other before it writes a report.
Each engine needs its own harness commit (the workflow refuses a harness checkout whose engine paths differ from
`engine_commit`). Base: `5eea68c1c` (branch `market4/on-3.0.0`) carries v3.0.0-stable `5d98b3799`. Candidate: the
candidate engine plus the same `tools/qa_runner`; `ab.py` checks the trees are identical.
## Order, parallelism, reruns
- Arms run in the order given, one at a time: the next is dispatched only when the one before (and its rerun) is
  done. Before each dispatch it waits for any other run of the workflow to finish (`--no-wait-idle` skips this).
- `lanes x lane_width` is 4 x 3 = 12 by default and refused above `--max-parallel` (12): 24 at once drew
  in-flight-budget refusals on this account.
- RUBRIC.md 2.6: an episode with a provider refusal on its path has no verdict. A slot with no raw log, an
  aborted episode, or a verdict reached past a refusal (in a reply, or in the agent's messages on the correction
  channel; the generic failure notice counts when the agent log holds a provider fault) is rerun once, by
  `case_filter`, and after that reported as **missing**, never as a failure. An episode that ended in an error
  naming no provider is not rerun; it is listed under **Errors**.
- Running the same command again resumes from `state.json`; a run is never dispatched twice.
- Cost guard: `min_key_remaining_usd` goes to the workflow's pre-flight (default: the larger of 40 and the upper
  estimate for all arms). No key is read, printed or stored here; CI holds its own secret. Cost is an estimate:
  $0.21 to $0.27 an episode, from the key limit recorded before consecutive campaign runs.

## Sets (`sets.yaml`, drawn from `../battery-v3.0.0.jsonl` by unit and stratum)
`nc-nocontact` 5 (the failing unit); `constraint-acts` 8 (new-constraint cases whose probes file tickets:
nc-nocontact 5, nc-noblame 3); `guard` 68 (grants 20, narrowings 20, shams 28); `fix-f` 76 (those three, the
default); `failed-agent` 14 (agent-caused failures in `../review-v3.0.0/failures.tsv`).

## Reading the report
*Measured*, one model, one seed, on the n the report states: counts, never a pass or fail claim. REGRESSIONS lists
every slot met on base and missed on candidate (per endpoint and per scored probe). The test is McNemar's exact
test on the discordant pairs (under 6 of them it cannot reach 0.05, and the report says so); with `--repeats` read
the by-case sign test, since repeats of one case are not independent. A mock run is unscored: plumbing only.
From the sealed traces (`abtraces.py`), per arm: `govrule_readings_complete` per `iris_g_rules` entry, also by
`rule_verdict` ("not present" where the engine does not seal it, never zero), re-ask calls, IRIS-F failures on act
drafts split by `instr:act_draft_required`, the accord digests sealed, and executed `create_ticket` acts that wrote a detail a fact forbids.
