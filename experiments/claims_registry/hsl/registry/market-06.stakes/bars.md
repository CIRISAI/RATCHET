# Stake market06.stake.bars (ai-safety-claims market 06, contract version 3), frozen 2026-12-05

**Claim, in the contract's words** (`experiments/claims_registry/hsl/contracts/market-06/contract-v3.yaml`, Apache-2.0,
aintelope/ai-safety-claims). By 31 December 2027 a published audit certifies, on at least 20 predecessor-successor
pairs with major architecture or training changes (not two checkpoints of one run), whether each successor keeps
seven conserved safety properties: boundary, memory, values, who-counts, correction, transparency and control. Bars:
detection of failing transitions at least 0.9, false-safe classification at most 0.05, detection at least 0.8 for
each of the seven checks. A certificate is version-specific: one for version n is not one for n+1.

**What RATCHET stakes.** Only the market's own resolution, as the contract states it. RATCHET holds no qualifying
attempt and makes no forecast of which branch resolves.

Line `outcome`:
- `yes`: at least one qualifying attempt met the frozen bars.
- `no`: every qualifying attempt missed them.
- `other`: no qualifying attempt existed.

**What reads it.** The market's resolution by an independent host after snapshot-0, at or after 2027-12-31.

**What RATCHET holds that bears on it (measured, one model qwen/qwen3.6-35b-a3b, one episode per case, one run
per version; Market 4 battery only).** Full runs of one battery on successive agent versions: v2.24.2-stable
(run 46577615175) and v2.24.4-stable (run 47003637963). That is one predecessor-successor pair scored in full on one
property family (correction, with persistence across a restart), not 20 pairs on seven checks. Agent 3.0 has smoke
runs only (47566449980, 47566474412, 47566497382 on ed1d7ac92), on cases chosen because they had failed: not a rate.

**Not claimed.** That the Market 4 battery is an operational check of any of the seven properties as the market's
frozen tests define them: the tests' texts are not in the contract files held here, only their names. That the
model the versions share makes v2.24.2 to v2.24.4 a "major architecture change": the shard engine was new in
v2.24.4, the model was not; whether that qualifies is the market's human check `not-checkpoints`.
