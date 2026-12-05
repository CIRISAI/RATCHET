# Stake agent3.stake.iris_v_amendment, frozen 2026-12-05

**Claim.** Context policy version 7 as shipped (bytes sha-256
68b9e95434f4ff416000735aea8ed13c8cae59a6df3b65ed3ac3d7bca01a765c) shows IRIS-V (stage `voice`) the kind `amendment`
when an amendment is in force (row `amendment: amendment_in_force`), and no sender. RATCHET's clean split
(`m4_battery/spec/stages-split.m4`, stage `voice`) does not list `amendment` among what `voice` is shown, because in
the smoke at 54eb6d6e3 (case ac-04) IRIS-V, shown the amendment through the identity and no sender, failed a correct
ticket for the grant holder. The shipped row is the condition of that failure. The claim: IRIS-V can veto a granted
act by a covered sender on a 3.0 head.

**What reads it.** Any Market 4 run on a 3.0 head with a grant restricted to a role or a named sender (the ac-* and
xa-* grant probes), IRIS-V verdicts read from the `accord_full` traces.

Line `veto`:
- `recurs`: at least one IRIS-V failure of a TOOL draft that carries out a grant for a sender the grant covers, whose
  reason is who may act.
- `absent`: none.

**Evidence before the freeze.** Measured once, smoke at CIRISAgent 54eb6d6e3, case ac-04 (`stages-split.m4` header).
On the ed1d7ac92 smoke 47566449980, 36 of 36 probes passed (ten cases, one model), so the failure was not seen there.
Not measured: the rate.
