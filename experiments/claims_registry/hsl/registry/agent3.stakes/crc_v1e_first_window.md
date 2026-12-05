# Stake agent3.stake.crc_v1e_first_window, frozen 2026-12-05

**Claim.** The first capacity window composed over agent 3.0 traces (trace schema version 4, projection crc-v1e)
emits evidence and no score, because crc-v1e has no anchor and no decision rule and no floor or window length is
pre-registered (`release/calibration/crc-v1e/README.md`, Labels; RATCHET `CLAUDE.md`, "Agent 3.0": "until they are
pre-registered a schema-4 window emits evidence and no score"). crc-v1s has neither an anchor nor a decision rule
either. A value from the twelve-column row is uncalibrated, and N_eff under crc-v1e is not comparable with crc-v1's
or crc-v1s's.

**What reads it.** The first `capacity:*` row any composer writes over a window of schema-4 traces, read together with
the RATCHET repository's record of pre-registrations at that date.

Line `first_window`:
- `evidence_only`: the row carries no score.
- `score_after_preregistration`: it carries a score, and a decision rule, floors and a window length were
  pre-registered before any crc-v1e value was read.
- `score_without_preregistration`: it carries a score and no such pre-registration precedes it.

**Evidence before the freeze.** Declared, not measured: the README's labels. The loader has read real schema-4 traces
once, a mock pair whose columns are constant (no N_eff from it). No live schema-4 trace has been through persist's
summary or the server's scorer outside their own tests.
