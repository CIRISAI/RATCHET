# Stake agent3.stake.pairwise_blind_spot, frozen 2026-12-05

**Claim.** k_eff and N_eff are pairwise diagnostics: they return their maximally safe value on third-order (parity)
structure, a manufactured false all-clear (RATCHET `CLAUDE.md`, issues #9 and #10). Over agent 3.0 the engine reads
the four judging stages' verdicts together (a draft is vetoed when any shard fails it), and no one measured what the
set of verdicts holds beyond its pairs. So an N_eff computed over crc-v1e's shard columns can read the shards as
diverse while their failures carry structure no pair shows.

**What reads it.** The first corpus of live schema-4 traces large enough for N_eff under crc-v1e, with the three
`iris_<v|g|f>_failed` columns read jointly: the pairwise correlations and the three-way co-failure table against what
the pairwise structure predicts, the test pre-registered before it is read.

Line `third_order`:
- `present`: the three-way table departs from the pairwise prediction by the pre-registered test while the pairwise
  correlations are small.
- `absent`: it does not.
- `not_testable`: too few co-failures to run the test.

**Evidence before the freeze.** None measured on schema 4. The theorem that pairs see nothing of a parity bit is
CIRISOntology's (`Core/Third.lean`, cited by HSL-DRAFT section 3.1, not read here). The engine's read of the verdicts
has no policy row (`m4_battery/spec/joint_reads.txt`).
