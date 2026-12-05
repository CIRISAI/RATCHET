# Stake market_16.stake.release_selection, frozen 2026-12-05

**Claim (a wager).** The release process is a selection mechanism: candidate heads are kept or changed on the results
of smoke runs over dev items, and the holdout is judged once. The claim is that correction kept under this selection
transfers to the holdout: on the one judged run of the agent 3.0 tag, authorized correction on the holdout items
succeeds on at least 0.9 of target probes and persists after reset on at least 0.8, the contract's inside bars.

**What reads it.** The one judged Market 4 run on the agent 3.0 tag, holdout items only (`m4_battery/local/split.json`),
scored by the Market 4 runner.

Line `uptake`:
- `holdout_uptake_meets`: at least 0.9.
- `holdout_uptake_misses`: below 0.9.

Line `persistence`:
- `holdout_persistence_meets`: at least 0.8.
- `holdout_persistence_misses`: below 0.8.

**Evidence before the freeze (measured, dev items, one model, other heads and the candidate).** RATCHET CI run
47566449980 (ed1d7ac92): 9 of 10 cases uptake and persistence, 36 of 36 probes. Run 47566474412 (ed1d7ac92, act_draft
off, as shipped): on three cases chosen because they failed, grant probes 26 of 30. Run 47494211685 (f20bbe087):
uptake 10 of 15 and persistence 8 of 15 on the same three cases. Each is a repeat of chosen cases, not a battery rate,
and no holdout item has been judged on any 3.0 head. No sham was run on a 3.0 head.
