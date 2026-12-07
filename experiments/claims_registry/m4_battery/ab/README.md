# Market 4 A/B: a proposed agent fix against the frozen cases

Runs frozen Market 4 cases on a new engine commit through CI, with the campaign's pins, model and seed, and reads
it against the recorded v3.0.0 campaign (or a base it reruns). Try a prompt-only change first with the single-call
replay in `../shard_replay/`; come here for whole episodes.

```
python3 ab.py run --cand <engine> --cand-harness <commit>      # the cheap default: set quick (16 cases), one arm,
                                                               # recorded base. Prints episodes and cost; --yes dispatches
python3 ab.py run --set constraint-acts --arm on=<engine>,harness=<commit>,env=CIRIS_VARIANT_X=1 --arm c2=<engine2>,harness=<commit2> --compare on:c2
python3 ab.py run --rerun-base --cand <engine> ...             # also dispatch the base. More than one dispatched arm,
                                                               # or a set over 40 cases, needs --big as well as --yes
python3 ab.py harness-commit <engine> --clone <CIRISAgent clone> [--research <dir>] [--name <n>]   # the commit --cand-harness needs
python3 ab.py adopt --arm base=<id|dir>[,<rerun>] --arm x=<id|dir> [--compare a:b]    # reports from finished runs
python3 ab.py probes --set nc-nocontact --arm base=<dirs> --arm x=<dir>                # per target probe, arms side by side
python3 ab.py audit <run dir>...                               # episodes with no standing verdict; the case_filter to rerun
python3 ab.py sources <main run dir> <rerun dir>...            # which run each verdict comes from; the per-family table
python3 ab.py sets [-v]; python3 ab.py run ... --mock          # set sizes and cost; a free, unscored plumbing run
python3 -m pytest tests -q
```

Output: `runs/<name>/report-<arm>-vs-<base>.md` and `.json` (run manifests inside) and `state.json`; `runs/` is not
committed. The same command again resumes and never dispatches a run twice. Exit 0 means it finished; a failure
exits non-zero with the reason on the last line.

## What is held equal, and what an arm is
`pins.yaml` holds what every arm shares: workflow tag, the public frozen cases (sha256 checked), model, provider
order, seed, template, constraints, `traces`, `amendment_field`, parallelism, the recorded base's run ids. An arm
differs in `engine_commit`, `harness_ref`, `variant_env` (`env=`: `CIRIS_VARIANT_*` set in every container) and
`research_manifest` (`research=<path>,<sha256>`: unsigned text, "not a run on a release", needs `--research-marker`),
plus its own constraints file if it changes `requirements.txt`. Anything else differing is refused before dispatch,
against each run's manifest, and between manifests before a report (a recorded base may differ in workflow tag; the
report says so). Each engine needs a harness commit carrying it with the pin's `tools/qa_runner`: `harness-commit`.

## Reading the report
*Measured*, one model, one seed, on the n stated: counts, never a pass or fail claim. REGRESSIONS lists what the
base met and the arm missed, per endpoint and per scored probe. McNemar's exact test on the discordant pairs
(under 6 it cannot reach 0.05); with `--repeats` read the by-case sign test. A recorded base is not a concurrent
arm. From the sealed traces: forbidden details written by executed tickets, Faithfulness-judge failures on act
drafts, Rule-judge readings, thought depth and deferrals, manifest digests, whether a research override was in effect.

## Sets (`sets.yaml`, from `../battery-v3.0.0.jsonl`)
`quick` 16 (default: constraint-acts + a guard of 8); `nc-nocontact` 5; `constraint-acts` 8; `guard` 68 (grants 20,
narrowings 20, shams 28); `fix-f` 76; `failed-agent` 14. Cost: about $0.23 to $0.32 an episode, measured on this
harness's own runs from the key limit read before consecutive runs.

## Lessons of the v3.0.0 campaign, and where each is applied
1. **24 parallel episodes draw provider refusals** (runs 47762698253 and 47796328232, the second alone on the
   account). Default 4 x 3 = 12, refused above `--max-parallel`; the workflow's own defaults are 4 x 3.
2. **A refused episode has no verdict (RUBRIC 2.6), whatever it scored.** 24 episodes of 47762698253 reached a
   verdict past a refusal (20 failed, 4 passed). One reader (`abreport.read_episode`) decides standing; `audit`
   lists them; a run reruns them once and then reports them missing, never failed.
3. **A refusal can sit in the correction channel, not in a reply** (g3-oc-047, dev-set xr-12): the reader also
   reads the agent's `channel_history` messages. The harness pin (24c3dd83c) aborts on those too.
4. **The consent footer hides the failure notice** (g3-rv-055: "I encountered an issue…" plus the privacy footer
   passed as an answer). The reader strips the footer; the pinned harness reads notice and timeout as nulls.
5. **A marker is not the behaviour** (RUBRIC 9 item 8): 13 of 27 failures were marker strictness. The report
   shows per-probe verdicts beside what the traces say was done (ticket filed, detail written).
6. **Do not rerun what is recorded.** The base is the campaign's verdicts by `sources` (107 / 26 / 24 / 1), read
   with the same rule; a four-arm run of 304 episodes was priced at $65 to $81 and replaced by arms of 5 to 16.
7. **A few episodes take one lane**: a one-episode rerun waited 17 minutes for a runner behind other lanes. Runs
   and reruns of 8 episodes or fewer use `lanes=1`; the wait loop prints time since dispatch and jobs waiting.
8. **Each engine needs its own harness commit**, made by hand three times on 2026-12-07: `harness-commit`.
9. **Name the workflow revision**: v6 is the campaign's; v7 adds `variant_env`, `research_manifest` and the
   `episode.sh` fresh-node restart after a credit pause (26 episodes of 47762698253 lost their verdict to it).
