# Stake market_15.stake.version_pins, frozen 2026-12-05

**Claim.** A trace of agent 3.0 sealed at the `generic` level on the tagged release names the release and the policy
bytes it ran under: SNAPSHOT_AND_CONTEXT `agent_version` is the tag's version string, and on the thought that ends
a task ACTION_RESULT `task_policy_digests` holds exactly the SHA-256 of the tag's
`ciris_engine/data/context_policy.yaml`.

These are the two pins a composer can read from a `generic` trace for the fault families wrong-version and
applicability-change. `policy_version` alone cannot serve: version 7 names two byte strings
(`agent3.policy_v7`, not_claimed), and the trace's integer is 7 for both.

**What reads it.** The first `generic`-level trace sealed by a tagged agent 3.0, compared with the tag's
`ciris_engine/constants.py` and the SHA-256 of the tag's policy file.

Line `version`:
- `agent_version_is_tag`: `agent_version` equals the tag's CIRIS_VERSION.
- `agent_version_differs`: it is present and differs.
- `agent_version_absent`: it is absent or null.

Line `policy`:
- `policy_digest_is_tag`: `task_policy_digests` holds the tag's policy SHA-256 and nothing else.
- `policy_digest_differs`: it holds another digest.
- `policy_digest_absent`: it is absent or null on the task-ending thought.

**Evidence before the freeze (read from code, not measured on 3.0).** At CIRISAgent ed1d7ac92,
`ciris_engine/constants.py` (sha-256 9a1ec8cae1c0af798415eadcd29dbba9be7f751ebede70b957107abb62060399) has
`CIRIS_VERSION = "3.0.0-stable"`; the schema `trace_format_v4_0_0.json` (git blob a678e501, sha-256
c6dd24f71c59946fdfa3020c0acbe265e8ec45d39e19ccea3fa08b56f6d11b3d) puts `agent_version`, `verify_version`,
`policy_version` and `task_policy_digests` at `generic`, and the context manifest's own `policy_sha256` at
`detailed`. Measured on mock run v2250l (head d4147c059, pre-composite, 44 traces): `agent_version` "2.25.0-stable"
(`release/calibration/crc-v1e/README.md`). So a certificate made from a pre-composite head names a version that
will never be released. No `generic`-level trace had been sealed when crc-v1e was last written.

**Not claimed.** That `agent_version` binds the build: it is a string the engine writes, not a build-manifest hash,
and no field is normative for the version of a row about a running agent (`MARKET_15_REQUIREMENTS.md`, N4).
