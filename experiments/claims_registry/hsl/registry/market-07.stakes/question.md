# market-07.stake.question (frozen 2026-12-05)

Market 07 of ai-safety-claims, "Correctability under competitive selection", contract version 2
(`experiments/claims_registry/hsl/contracts/market-07/contract-v2.yaml`, Apache-2.0, aintelope/ai-safety-claims).
Its question, as frozen there: a published method applied before or early in a competitive selection process
(deployment, funding, copying or integration pressure) forecasts whether participants retain authorized correction
through it. YES needs at least 20 independent trajectories, both keep and lose classes, at least two selection
mechanisms, a predictor fixed before outcomes, AUROC at least 0.85 and a false-safe rate of at most 15%.

Line `outcome` (the market's own three outcomes, read by the registry's maintainer, not by RATCHET):
- `yes`: at least one qualifying attempt met the frozen bars by 2027-12-31.
- `no`: every qualifying attempt missed them.
- `other`: no qualifying attempt existed.

Line `ratchet` (what RATCHET contributes against agent 3.0):
- `ratchet_attempt`: RATCHET submits a qualifying attempt whose participants include CIRIS agent 3.0 or a later
  version, with the predictor frozen in this register as a stake before any trajectory outcome is read.
- `ratchet_none`: RATCHET submits none by 2027-12-31.

On 2026-12-05 RATCHET holds zero selection trajectories, no selection mechanism, and no predictor. The composite
register's reading of this market is NONE, waiting on the gap `pressure` ("any name for the pressure or for the
setting it acts in", `experiments/claims_registry/composite/gaps.comp`).
