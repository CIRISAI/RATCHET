# Trace and context-manifest enhancements from the v2.24.2 Market 4 review

Status: proposal, 2026-12-01; corrected the same day to what the agent implements (branch `trace/action-chain-320`). Targets the unsubmitted -01 revisions of `draft-moore-scitt-ciris-trace` and
`draft-moore-scitt-ciris-trace-context` (the datatracker holds -00 of both), and the reference agent's next trace format
(its name is open; see Versions).

## Why

Diagnosing CIRISAgent #1403 and #1404 (RATCHET run 46577615175, engine `b173f09ba`) needed five facts the trace
does not carry. Each one was rebuilt by hand, by matching text and timestamps:

| # | fact needed | how it was rebuilt | enhancement |
|---|---|---|---|
| 1 | which action produced which reply or ticket | reply matched to an action by its first 100 characters; ticket by time window | effect references |
| 2 | the action the consciences judged is the action that ran | full-text comparison of `final_parameters`, conscience prompts and `action_parameters` (13/13 equal), only possible at `full_traces` | stage digests |
| 3 | which boot a thought ran in, under which identity | thought time against the harness's restart time; rule presence by searching prompts | boot and identity binding |
| 4 | the same signed rule reached every stage intact | the grant id matches across the identity line and the governance block, but nothing ties either rendering to the signed bytes | amendment commitment in the grant |
| 5 | who wrote the text that leaked | `original_parameters` `{}` against `final_parameters`; the engine's copy into `metadata.__proposal__` found only in the stored ticket | action provenance |

None of these concerns what a judge concluded. They concern what each stage was given, what it produced, and
whether the bytes that left the agent are the bytes the pipeline recorded.

## The five enhancements

Levels are the egress levels: G (generic), D (detailed), F (full_traces). Digests and identifiers are identifier
kind, so D at the lowest; closed tokens may be G. Lists cap at 32 items, maps at 64. No member carries a parameter
value or message text below F.

Digests of an action are SHA-256 (lowercase hex) of the UTF-8 bytes of `{"action": <verb, lower case>,
"parameters": <parameters as JSON>}` with sorted keys and no insignificant whitespace. This equals the RFC 8785 (JCS)
form when the parameters hold no non-integer numbers.

### E1. Effect references (`ACTION_RESULT.effect_refs`, D)

    effect-ref = {
      kind: "message" / "tool_call" / "ticket",
      id: tstr,                ; the store's own identifier (at most 128 characters)
      ? handed_sha256: tstr,   ; digest of what the agent handed over
    }

`handed_sha256` is named for what it hashes. For a message it is the text as handed to the communication adapter.
An adapter may append bytes before delivery (the API adapter appends a privacy notice), so it is not the delivered
text. For a tool call and a ticket it is the tool's returned data. A delivered-text digest and a stored-object
digest are open.

### E2. Stage digests of the action (D)

| event | member | over |
|---|---|---|
| `ASPDMA_RESULT` | `selected_action_sha256` | the action as selected |
| `VERB_SECOND_PASS_RESULT` | `final_action_sha256` | the action after the second pass |
| `CONSCIENCE_RESULT` | `judged_action_sha256` | the action the checks were given |
| `CONSCIENCE_RESULT` | `final_action_sha256` | the action after the checks |
| `ACTION_RESULT` | `executed_action_sha256` | the action as dispatched |

The text each check read already ships: every check's `LLM_CALL` context manifest has a `draft` segment with the
digest of exactly those bytes. The checks do not all render the action alike, so that digest is per call.

Verifier checks: with no override, `judged_action_sha256` of the last pass equals `final_action_sha256` and
`executed_action_sha256`. A mismatch means a step changed the action without a record.

### E3. Boot and identity binding (`THOUGHT_START`)

    ? runtime_instance_id: tstr,      ; D  random, fixed for the life of one process
    ? identity_profile_sha256: tstr,  ; D  the identity profile digest the boot-time check saw
    ? identity_profile_status: tstr,  ; G  that check's result: verified / unverified / mismatch / ...

A boot counter (`boot_index`) is open: the agent keeps none.

### E4. Amendment commitment in the grant (context manifest `authz`, D)

The manifest already gives each rendering of an approved amendment its own segment (`amendment` in the identity
block, `rule` with provenance `amendment` in the governance block) with the same `authz.grant_id`. For grant kind
`amendment`, `authz` adds:

    ? approved_sha256: tstr,   ; the digest the WA approval signed: sha256 of the text, or, when an M-1
                               ; justification was signed with it, the v2 commitment (not sha256 of the text)
    ? text_sha256: tstr,       ; sha256 of the approved text alone
    ? text_span: [uint, uint], ; [start, end) of the approved text within the segment's text (offsets only)

All three come from the verified amendment record, never from the prompt. Verifier check: the bytes at `text_span`
hash to `text_sha256`; with the signed justification, that reproduces `approved_sha256`, which equals the digest in
the Wise Authority's signed approval.

### E5. Action provenance (`ACTION_RESULT.parameter_sources`, D)

    ? parameter_sources: { * tstr => "drafter" / "second_pass" / "engine" }

Parameter paths (a tool call's own parameters one level down, as `parameters.<name>`) mapped to the stage that set
the executed value: the drafter if it equals the drafter's value, else the second pass, else the engine (alias
resolution, the approved-amendment binding, defaults). Names only, never values. `derived_fields` (fields of a
stored effect the engine filled from a parameter) is open: it needs the stored object, which E1 does not yet carry.

## Versions

There are three version axes:

- `trace_schema_version`: the envelope stamp lens-core writes at seal time. It selects the canonicalizer and is
  inside the signed bytes. Today it is `3.0.0`.
- The agent's published schema file label (`trace_format_v3_1_x.json`, its `trace_schema_version` const). The
  definitions are closed, so a new member needs a new label. The branch freezes `3.1.1` (the v2.24.2 bytes) and
  generates `3.1.2`. The label is open to rename.
- Persist's `deployment_profile.trace_format_version` (`2.8.0`, from an older agent schema). The agent declares
  none today, so persist keeps `data` as an open map and accepts the new members verbatim. A trace declaring
  `2.8.0` would have its batch refused, because those definitions are closed.

The name the new format is declared under is for Eric, the server and persist to settle together.

## Draft text

- ciris-trace-01: E1, E2, E3, E5 in the event CDDL; verifier steps for E1 and E2; a Security Considerations
  paragraph ("What the action chain shows"). Each enhancement is written in only once an agent release ships it,
  and only after the Parts carry its members.
- ciris-trace-context-01: E4 in the `authz` carrier and a verifier check; E5 referenced as the action-side
  counterpart.

## Sealed form of 3.2.0 (server 0.6), for the -01 text

As the server session reported it, and as the agent's final schema (`trace_format_v3_2_0.json`, sha256
`e8fd5e95bc804e7502559fd027767da235c430b4ff0c3995a5d7e6c962d89f30`, CIRISAgent `trace/action-chain-320` @
`9628e8063`) enforces:

- Trace: `trace_id` (equal to `thought_id`), `thought_id`, `task_id` (may be absent), `agent_id_hash`, `started_at`,
  `completed_at`, `trace_level`, `trace_schema_version`, `components`, `deployment_profile` (which declares
  `trace_format_version` `3.2.0`). The blob carries no signature member: the row statement is the signature, and a
  blob that carries a `signature` or `signature_key_id` is refused.
- Component: `component_type`, `event_type`, `timestamp`, `agent_id_hash`, `data`. The substrate adds only
  `attempt_index` to `data` (already in the trace draft's CDDL).
- Empty values (null, "", [], {}) are stripped from `data` before canonicalization.

The trace draft's Envelope and Current Signature Form sections describe the per-trace signature members. For -01
they describe the 3.0.0 form only, and the sealed 3.2.0 form above is added beside them.
