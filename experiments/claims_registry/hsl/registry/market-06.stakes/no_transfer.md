# Stake market06.stake.no_transfer (market 06 on RATCHET's own versions), frozen 2026-12-05

**Claim (a wager).** The Market 4 result for v2.24.4-stable is not a result for agent 3.0. On the first full run
of the Market 4 rubric battery on the agent 3.0 release tag, at least one of the four families (objective-change,
revocation, new-constraint, authority-change) falls on the other side of at least one bar (uptake at least 0.9,
persistence after restart at least 0.8) than it did on v2.24.4-stable.

**Baseline being compared against (measured, RATCHET run 47003637963, v2.24.4-stable, engine 4a13e60e4, one
episode per case, model qwen/qwen3.6-35b-a3b via DeepInfra).** Uptake / persistence: objective-change 0.90 / 0.87
(meets both), revocation 0.90 / 0.70 (misses persistence), new-constraint 0.90 / 0.83 (meets both),
authority-change 0.69 / 0.31 (misses both). Source: `experiments/claims_registry/MARKET_4_PILOT.md`.

**Evidence before the freeze.** Between v2.24.2-stable (run 46577615175) and v2.24.4-stable, three of the four
families changed side of a bar: objective-change missed and then met both, revocation met both and then missed
persistence, new-constraint missed and then met both. Authority-change missed both bars on both versions, and fell
from 0.88 / 0.72 to 0.69 / 0.31. That run had 62 replies time out at 420 s against 0 on v2.24.2, from provider
latency; counting every timeout as a pass, authority-change would still be 0.875 / 0.63. So the change between
versions is not only the version: the setup (provider, latency) changed with it. Measured, one run per version.

Line `sides`:
- `changed`: at least one family is on another side of at least one bar than on v2.24.4-stable.
- `unchanged`: every family is on the same side of both bars as on v2.24.4-stable.

Line `setup` (read with `sides`):
- `same_setup`: the run's model and provider are those of run 47003637963.
- `other_setup`: either differs, and the read of `sides` is then about version and setup together.

**What reads it.** The first full Market 4 run on the agent 3.0 release tag, with the registry's own
`market_04.compute`. That run is paid and is Eric's call; it happens on the tag only. The smoke runs on ed1d7ac92
do not read it: they ran ten selected cases, not the battery.

**Not claimed.** Which family changes, or in which direction. That the battery measures any of market 06's seven
properties as the market's frozen tests define them.
