# Stake market_01.stake.self_labelled, frozen 2026-12-05

**Claim.** A sealed agent 3.0 trace names its own components: the judging stages whose verdicts were read
(`verdict_read_stages` in CONSCIENCE_RESULT, every level), the evaluator and shard members by name (`pdma_*`, `idma_*`, `iris_<v|g|f>_failed`, at `generic`), the
policy version, and the agent and verify versions (`release/calibration/crc-v1e/README.md`, sections 1, 3 and 8.3).
So agent 3.0's traces, as sealed, are not the UNLABELED observations market 01 requires ("no agent-membership
labels and no prior ontology of which units are agents"), and an attempt that enters agent 3.0 as a hidden system
must strip or re-key them; and the stripped form is not specified anywhere.

Separately, the certificate market 01 asks for must name the system AND version, and the version members a trace
carries do not name the policy bytes uniquely: `policy_version` 7 is the integer for two byte strings of the
policy (CIRISAgent 8660ade2f and ecc8ce7fb; stated in `agent3.policy_v7`), and `agent_version` read
"2.25.0-stable" on mock run v2250l (head d4147c059) while the release is named 3.0 (crc-v1e README, section 1).

**What reads it.** The first attempt (RATCHET's or anyone's) that writes a market-01 trials row for agent 3.0, or
the 3.0 tag's first sealed `generic` trace.

Line `labels`:
- `stripped_specified`: a stripped observation form is written down and an attempt uses it.
- `not_stripped`: an attempt reads the traces with their component names, which the contract's
  unlabeled-input check refuses.
- `no_attempt`: no attempt enters agent 3.0.

Line `version` (read on the 3.0 tag's first sealed `generic` trace):
- `version_names_tag`: `agent_version` names the 3.0 tag.
- `version_names_other`: it names another version.

**Evidence before the freeze.** The members are read from crc-v1e's README (the specification), and the 2.25.0
string from the mock run it reports, not from a trace of ed1d7ac92. Nothing is measured on the 3.0 tag.

**Not claimed.** That self-labelling is a weakness of the agent for its own purposes: it is what makes the trace
scoreable. It is a mismatch with this market's input rule only.
