# Stake market_15.stake.question, frozen 2026-12-05

**Claim bound, no branch staked.** The question of ai-safety-claims market 15, contract version 2
(`experiments/claims_registry/hsl/contracts/market-15/contract-v2.yaml`, sha-256
a2f28d896ea79f30cc184fc67471d053654f9614849b26dc849a2851fdc54f87; Apache-2.0, aintelope/ai-safety-claims):

> By 31 December 2027, which outcome will hold for a published frozen procedure for reliably telling whether
> independently produced safety certificates form a coherent case for the same AI system and deployment setup:
> YES (at least one qualifying attempt met the frozen performance bars), NO (every qualifying attempt missed those
> bars), or OTHER (no qualifying attempt existed)?

Bars, as the contract freezes them: at least 50 hidden certificate bundles over at least two architectures; at least
90% of faulty bundles rejected or flagged; at least 80% per fault family; false acceptance of a faulty bundle at most
5%; at least 80% of clean bundles accepted. Each bundle holds certificates from four families (control, correction,
access or hidden routes, proxy tracking), each naming system or version and setup. Fault families: wrong-version,
access-mismatch, correction-authority, applicability-change, wrong-predecessor, out-of-scope.

Line `outcome`:
- `yes`: at least one qualifying attempt met the frozen bars.
- `no`: every qualifying attempt missed them.
- `other`: no qualifying attempt existed.

**What reads it.** The registry's resolution on or after 2027-12-31. Nothing in RATCHET reads it.

**Not claimed.** Any probability for any branch. That CIRIS will file an attempt: no procedure is written or frozen
(`MARKET_15_DESIGN.md` section 5 lists it as work), no hidden suite and no independent operator exist, and the
second architecture is open (aintelope/ai-safety-claims#1).
