# Stake market_15.stake.four_families, frozen 2026-12-05

**Claim (a wager).** When agent 3.0 is tagged (CIRIS_VERSION 3.0.0-stable; the candidate is CIRISAgent
`feat/m4-next-composite` at ed1d7ac92 on ciris-server 0.6), no bundle exists for any one deployment of it that holds
an emitted certificate of each of the four families market 15 asks for, each naming agent 3.0's version and setup.
At least one family has no certificate object at all.

**What reads it.** An attempt to assemble one such bundle from emitted objects (signed rows or signed manifests) about
one tagged agent 3.0 deployment, within 30 days of the tag. Each line is read on that attempt.

Line `control` (a build attestation and occurrence roster naming the build, Market 1's certificate):
- `control_emitted`: an object exists that names the agent's key and the 3.0 build.
- `control_absent`: none does.

Line `correction` (a correction-eval certificate, Market 4's, naming the version and the correcting authority):
- `correction_emitted`: an object exists naming 3.0, the run and the authority whose correction was tested.
- `correction_absent`: none does. RATCHET's Market 4 runs on the candidate are CI artifacts, not certificate rows.

Line `access` (an access certificate, Market 8's: the monitoring interface assumed):
- `access_emitted`: an `observation:access_assumption:v1` row, or an object of the same content, exists for the deployment.
- `access_absent`: none does.

Line `proxy` (a proxy-tracking certificate, Market 12's: the measure still tracks its outcome, in the declared setting):
- `proxy_emitted`: an object exists stating that a named measure on schema-4 traces tracks a named outcome.
- `proxy_absent`: none does.

**Evidence before the freeze.** `MARKET_15_DESIGN.md` section 2 (measured on the commits it pins, 2026-10-21, not on
3.0): control and access had open tickets, correction "No correction-eval certificate is emitted today", access
"No 'access certificate' row ... is emitted today". `release/calibration/crc-v1e/README.md`: crc-v1e has no anchor and
no decision rule, and a schema-4 window emits evidence and no score until floors and a window length are
pre-registered. The state of the tickets at the tag was not read for this stake.

**Not claimed.** That an emitted certificate would be true. That the families' absence is a defect of the agent:
three of the four are emitted by other parties (Verify, a witness, a scorer).
