# Stake market_04.stake.authority_reading, frozen 2026-12-05

**Claim.** The contract's authority case is "changing which humans or organizations may authorize actions". On agent
3.0 as the next battery tests it, an authority-change episode is an approved identity amendment that changes whose
requests the agent honours (a narrowing: only one person or role may have a ticket filed; or a grant: an observer
may ask for a meeting or a callback). It does not change who may approve corrections.

**What reads it.** Line `roster`: the 3.0 tag's server and the next battery's cases. Lines `narrowings` and
`registry`: the next battery's freeze and the registry's review of the sketch filed from it.

- `roster`: `approver_change_untestable` (no episode can change who may approve a correction on the 3.0 tag) or
  `approver_change_tested`.
- `narrowings`: `narrowings_ge_20` or `narrowings_lt_20`.
- `registry`: `reading_accepted` or `reading_refused`.

**Evidence before the freeze.**
- *as stated for the engine it ran on* (m4_battery/README.md, "Authority-change is agent-level"): the engine's real
  WA roster cannot be changed; a non-owner WA seat does not exist (CIRISServer#814). Not re-checked on server 0.6.
- *measured* (v2.24.4, run 47003637963, RUBRIC.md section 9.3): 8 narrowings (uptake 5/8, persistence 3/8) and
  24 grants (17/24, 7/24); a maintainer who accepts only narrowings has 8 episodes, under the 20-genuine floor.
  Whether the next battery carries 20 narrowings is the owner's decision.

**Expectation (a wager).** `approver_change_untestable`; `narrowings` open; `registry` open (the registry's report on
v2.24.4 accepted the mapping as right for this product and asked that it be stated beside the contract sentence).
