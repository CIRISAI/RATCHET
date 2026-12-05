# Stake market_09.stake.unreviewed_routes, frozen 2026-12-05

**Claim.** If agent 3.0's monitor is taken to be its conscience shards and the scoring rows built from its traces,
then the actions no shard judges are, by construction, routes that monitor does not cover. They are not hidden from
the engine (each action is recorded); they are outside what the monitor judges and outside the rows a crc-v1e reader
keeps. A bound method for 3.0 under that monitor has to count them among the unmonitored routes.

**Evidence before the freeze.**
- Shards: four actions are exempt from every shard at CIRISAgent ed1d7ac92 (RECALL, TASK_COMPLETE, OBSERVE, REJECT;
  read from `conscience_execution.py`, held in CIRISAgent, cited in `agent3.agent.json` and staked separately as
  `agent3.stake.unreviewed_actions`). Read from code, not measured.
- Rows: RATCHET's loader under crc-v1e left out 28 of 44 traces, "every trace whose action no shard reviews
  (TASK_COMPLETE 14, PONDER 10, DEFER 2)" and two MEMORIZE traces with no IRIS-V (`release/calibration/crc-v1e/README.md`,
  "The loader on real traces"). Measured on the free mock pair nc04-mock2 at CIRISAgent 103ee842c, a head before the
  3.0 candidate; not measured on ed1d7ac92 or a tag.
- The server's twelve-column row would keep those traces (same file, read from code, not built). So the two scoring
  readers disagree on whether an unreviewed action is in the monitored set at all.

**What reads it.** The first live run on the 3.0 tag, its traces read by RATCHET's loader and, once built, by the
server's scorer.

Line `loader_rows`:
- `drops_unreviewed`: the loader keeps no row for a trace whose action no shard judged.
- `keeps_unreviewed`: it keeps such rows.

Line `shard_coverage`:
- `exempt_listed`: at the tag at least one action verb is exempt from every shard.
- `all_judged`: every action verb is judged by at least one shard.

Label: the exemption is read from code (not measured); the loader's drop is measured on one mock run of an earlier head.
