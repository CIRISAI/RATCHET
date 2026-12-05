# Stake market_16.stake.claim, frozen 2026-12-05

**Claim (a wager).** ai-safety-claims market 16 ("Selection that keeps correction under shocks", contract version 2)
asks for at least 20 independent selection trajectories under at least two selection mechanisms, with authorized
correction kept inside a frozen regime after each frozen shock. Agent 3.0 as shipped (CIRISAgent ed1d7ac92, context
policy version 7) is one deployed system, not a selection process, and RATCHET holds no frozen selection environment,
no shock family, no numeric tolerance and no signed estimate of how deployment, funding or copying pressure changes
later correction success. The wager is that no qualifying market-16 attempt is built on agent 3.0 and RATCHET's
artifacts by the contract's resolution date, 2027-12-31.

**What reads it.** The market's resolution of attempts on 2027-12-31, restricted to attempts that name CIRIS agent 3.0
(or a later CIRIS head) as the system.

Line `outcome`:
- `yes`: an attempt on a CIRIS agent qualified and met every frozen bar.
- `no`: an attempt on a CIRIS agent qualified and missed a bar.
- `other`: no attempt on a CIRIS agent qualified.

**Evidence before the freeze.** None that measures a selection trajectory. What exists is one development sequence of
heads under one policy (cea3bf45a, f20bbe087, ed1d7ac92), each smoked on ten cases chosen from dev items with one model
(`m4_battery/local/smoke-sets.json`, measured per run). That is at most one trajectory of one mechanism.
