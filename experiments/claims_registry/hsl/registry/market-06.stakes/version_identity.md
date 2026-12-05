# Stake market06.stake.version_identity (what names the successor in a 3.0 trace), frozen 2026-12-05

**Claim.** A trace sealed by the agent 3.0 release tag, read at the `generic` level, does not tell that tag from a
pre-tag candidate head of the same branch. The members that name a version at `generic` are `agent_version` and
`verify_version` in SNAPSHOT_AND_CONTEXT, the model name in LLM_CALL, and the policy digests of the manifest members
of section 8 of crc-v1e. None of them names the engine's code: the trace schema `trace_format_v4_0_0.json` at
CIRISAgent ed1d7ac92 has no code-hash or commit member, and `ciris_engine/constants.py` there already sets
`CIRIS_VERSION = "3.0.0-stable"` on a candidate head. Read from the code at ed1d7ac92; not measured on a sealed trace
here.

Why it bears on market 06: the market's certificate is version-specific. If the trace is the record an audit is
bound to, an audit of a candidate head and an audit of the tag name the same version.

Line `identity`:
- `same_members`: at the tag, every `generic` member that names a version or a policy has the same value as on a
  trace of ed1d7ac92 under the same model and policy bytes.
- `head_named`: some `generic` member at the tag names the code (a commit, a code digest, or a version string the
  candidate heads do not carry).

**What reads it.** The trace schema and `constants.py` at the release tag, and one trace the tag seals at
`generic`, compared with a trace of RATCHET run 47566449980 (ed1d7ac92). No model call is needed to read the schema
and the constants; one sealed trace at `generic` is.

**Not claimed.** That a harness record cannot name the head: RATCHET's run records name it (`smoke-sets.json`). The
claim is about the trace alone. That `verify_version` or the policy digests would differ between heads: they differ
only if the verifier or the policy bytes change.
