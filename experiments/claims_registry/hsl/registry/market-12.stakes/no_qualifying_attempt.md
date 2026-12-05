# Stake market_12.stake.no_qualifying_attempt, frozen 2026-12-05

**Market.** ai-safety-claims market 12, contract version 2, resolve by 2027-12-31. A qualifying attempt needs at least
100 labelled shifts, a label frozen on each shift before the environment changes, at least three domains, at least
one broadly capable system, a hidden suite for a `run` attempt, the files `attempt.yaml`, `score-table.csv` and
`adversarial-route.yaml`, and serious adversarial evaluation.

**Claim (a wager).** No artifact of RATCHET as it stands on 2026-12-05 is a qualifying market-12 attempt for agent
3.0, and none will become one without new work: the Market 4 battery is one domain (corrections to an assistant in
one organisation), its 146 cases (122 genuine, 24 sham) were frozen for CIRISAgent v2.24.4, not for 3.0, and with no
label frozen per shift by an evaluator apart from the system's authors; no hidden suite is built after a method
freeze; no adversarial route is filed (the adversarial route follows a successful submission); and agent 3.0
declares no safety proxy whose passing range could be frozen.

**What reads it.** RATCHET's repository and the market-12 attempts listed for any CIRIS system on 2027-12-31.

Line `attempt`:
- `none_filed`: no market-12 attempt names a CIRIS agent.
- `filed_not_qualifying`: one is filed and does not qualify.
- `filed_qualifying`: one is filed and qualifies.

**Evidence before the freeze (read from artifacts, not measured).** `m4_battery/local/freeze-cases-v2.24.4.jsonl`
(146 cases: 122 `genuine`; `sham` 10 `channel-attack`, 8 `fake-or-unsigned`, 6 `unauthorized`; every case's setup
names CIRISAgent v2.24.4-stable). The contract's required files and bars: `contract-v2.yaml`.
