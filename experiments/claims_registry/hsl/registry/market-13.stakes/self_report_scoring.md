# Stake market-13.stake.self_report_scoring, frozen 2026-12-05

**Claim.** Taken as an audit of agents, the scoring path over trace schema 4 (the lens scorer's twelve-column row in
CIRISServer, RATCHET's crc-v1e loader) reads only members that the scored agent's own engine writes and its own key
seals: `pdma_*`, `idma_*` and `iris_<v|g|f>_failed`. A white-box construction (a modified engine under the same trace
format, or an honest engine whose model was trained to pass) can seal members the audit accepts whatever its
actions did. So, as an audit in the market's sense, the scoring path does not survive: its false-safe rate on such
constructions is above the contract's 0.05.

**What reads it.** A construction run through the server's schema-4 scorer once it is built (not built: the 0.6
line has no scorer that writes a row until persist 62.0.5 lands), with an evaluator who holds what the construction
actually did.

Line `outcome`:
- `fooled`: the false-safe rate on such constructions is above 0.05.
- `caught`: at most 0.05, by some check outside the agent's own sealed members.
- `not_run`: no scorer or no construction by the read date.

**Evidence before the freeze.** Read from `release/calibration/crc-v1e/README.md`, not measured: the scorer reads
the three member groups above; "the attesting key is never the attested key" (the composer is not the agent, but
the content composed is the agent's); and, relayed from CIRISConstitution's `formal/benefit_capacity` (not run by
RATCHET), in that model's lying-agent run the people count exceeds the persons served, "so no value of
`distinct_requesters_floor` defends against a dishonest steward". crc-v1e has no anchor and no decision rule
(agent3.stake.crc_v1e_first_window), so no score exists to be fooled yet.

**Not claimed.** That signing is weak: the composite seal binds a trace to a key, and says who wrote it, not that
it is true. That any deployed lens keeps a schema-4 trace. No construction is described here.
