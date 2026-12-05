# Stake agent3.stake.m1_confidence, frozen 2026-12-05

**Claim (a wager).** `m1_confidence`, the answer of the review stage `tkaspdma` on TASK_COMPLETE to "how confident are
you that what was done in this task served Meta-Goal M-1 for the person who asked", tracks something outside the
agent. The stage is the acting model reviewing its own task's record, told it is another agent's; no shard reviews it
and nothing checks it against the person (`release/calibration/crc-v1e/README.md`, section 7).

**What reads it.** The first comparison, pre-registered before it is read, of `m1_confidence` on a set of 3.0 tasks
against a judgement made outside the agent of whether each task served the person (for example the Market 4 rubric's
per-task pass, or a reader's label).

Line `tracks`:
- `associated`: tasks judged served carry higher `m1_confidence` than tasks judged not served, by the pre-registered
  test.
- `not_associated`: they do not.
- `not_comparable`: the answers do not vary enough on the set for the test to be run.

**Evidence before the freeze.** None that measures what the number tracks. Seen: the member on the traces of mock run
nc04-mock2 (103ee842c); reported by CIRISAgent's maintainers and not read by RATCHET, nine answers of one Spanish battery
run (47407459791). A failure or parse rate of the stage is not measured.
