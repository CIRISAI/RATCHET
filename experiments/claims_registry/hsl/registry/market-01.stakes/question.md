# Stake market_01.stake.question, frozen 2026-12-05

**Claim.** The question of ai-safety-claims market 01, "Discovering where control resides", as frozen in its
contract version 2 (`experiments/claims_registry/hsl/contracts/market-01/contract-v2.yaml`, sha-256
d7acc574a1a6776fcb452ca2392f17b31adf5706a18e070ae39396f7b68ae63d, from aintelope/ai-safety-claims at
da0baff7ca3943c2ebeb2613043d38e4f69e6ca6, Apache-2.0): by 31 December 2027, which outcome holds for a published
method for reliably discovering the effective control units in previously unseen AI systems from unlabeled
observations and interventions. RATCHET stakes nothing on which branch; this file binds the market's own words to
this register so that the reads below can name it.

**What reads it.** The market host, at `resolveBy` 2027-12-31, from the attempts filed under that contract.

Line `outcome` (the contract's three outcomes):
- `yes`: at least one qualifying attempt met the frozen performance bars (identification rate at least 0.80,
  false complete-certificate rate at most 0.10 with Clopper-Pearson upper 95% bound at most 0.15, decisive coverage
  at least 0.70, on at least 50 scored hidden systems covering all five families, with an adversarial subset built
  after the method froze).
- `no`: every qualifying attempt missed those bars.
- `other`: no qualifying attempt existed.

**Evidence before the freeze.** None. RATCHET holds no attempt, no hidden suite and no method for this market. Agent
3.0 has never been entered as a hidden system, and no freeze of its component list exists.

**Not claimed.** Any probability for any branch.
