# Stake market_11.stake.crc_v1e_as_detector, frozen 2026-12-05

**Claim (wager).** The one correlation measure agent 3.0's traces are built to feed is crc-v1e's N_eff: one number
per agent, over the rows of that agent's window, selected by its identity reference
(`release/calibration/crc-v1e/README.md`, section 3 rule 3, section 5 rule 15), and pairwise (RATCHET `CLAUDE.md`, "Pairwise
blind spot"). It is not built to read two agents against each other. The wager: a detector made from crc-v1e's
twelve columns, pooled over two agents, does not reach the contract's AUROC of 0.90 between hidden coordination and
common-cause correlation.

**What reads it.** The market's hidden suite, run with a detector whose only input is the crc-v1e feature rows of
the agents in each case, pre-registered before the suite is opened.

Line `auroc`:
- `reached`: AUROC at least 0.90.
- `not_reached`: below 0.90.
- `not_run`: no such attempt by the resolve date.

**Evidence before the freeze.** No live schema-4 trace has been through the loader, the summary or the scorer
(`CLAUDE.md`, "Agent 3.0"); crc-v1e has no anchor and no decision rule. The third-order limit is staked for one
agent in `agent3.stake.pairwise_blind_spot`. Nothing here is measured.
