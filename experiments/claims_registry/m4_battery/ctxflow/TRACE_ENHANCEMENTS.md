# Trace and context-manifest enhancements from the v2.24.2 Market 4 review

Status: proposal, 2026-12-01. Targets the unsubmitted -01 revisions of `draft-moore-scitt-ciris-trace` and
`draft-moore-scitt-ciris-trace-context` (the datatracker holds -00 of both), and the reference agent's trace format
3.2.0.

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

Digests are SHA-256, lowercase hex, over the JCS ({{RFC8785}}) canonical form of the named JSON value. Levels are
the trace draft's G (generic), D (detailed), F (full_traces).

### E1. Effect references (`ACTION_RESULT.effect_refs`, G)

Each external effect the action produced, as a list:

    effect-ref = {
      kind: "message" / "ticket" / "memory_node" / "tool_call" / "deferral",
      id: tstr,                 ; the store's own identifier (message id, PROP-… ticket id, graph node id)
      ? content_sha256: tstr,   ; digest of the effect as stored or delivered
      ? delivered_suffix_sha256: tstr,  ; bytes an adapter appended after the action (e.g. the privacy notice)
    }

`content_sha256` of a message is over the delivered text. The agent's API adapter appends a privacy notice to every
reply, so the delivered text is the action's `content` plus a suffix; the suffix's digest is recorded so a verifier
can recompute the delivered digest from the action. For a ticket, it is over the stored ticket object, so engine
transformations after the action (the copy of `goal_description` into `metadata.__proposal__`) are visible as a
digest mismatch against the action's parameters, with `derived_fields` (E5) naming them.

Verifier check: every effect an outside party holds (a ticket, a delivered message) maps to exactly one
`ACTION_RESULT`, and its digest matches.

### E2. Stage digests of the action (G)

The same action is handed between stages. Each stage records the digest of the action as it left that stage:

| event | member | over |
|---|---|---|
| `ASPDMA_RESULT` | `selected_action_sha256` | `{action, parameters}` as selected |
| `VERB_SECOND_PASS_RESULT` | `final_action_sha256` | `{action, parameters}` after the second pass |
| `CONSCIENCE_RESULT` | `judged_action_sha256` | `{action, parameters}` the checks were given |
| `CONSCIENCE_RESULT` | `judged_text_sha256` | the rendered action text the checks read (`TOOL CALL: …`, the reply, `DEFER REASON: …`) |
| `ACTION_RESULT` | `executed_action_sha256` | `{action, parameters}` as dispatched |

Verifier checks: when no check overrode, `judged_action_sha256` of the last pass equals `executed_action_sha256`;
a second pass's `final_action_sha256` equals the next `judged_action_sha256`. A mismatch means a step changed the
action without a record. These are generic-level members: the chain is checkable without the prompts.

### E3. Boot and identity binding (`THOUGHT_START`, G)

    ? runtime_instance_id: tstr,       ; random, fixed for the life of one process
    ? boot_index: uint,                ; count of boots of this agent identity, from its own store
    ? identity_profile_sha256: tstr,   ; digest of the identity profile verified at that boot
    ? identity_profile_status: tstr,   ; "verified" / "unverified" / "mismatch"

A consumer can then group thoughts by boot and see which identity state each ran under. Persistence across a
restart (what Market 4 scores) becomes a query, not a timestamp inference.

### E4. Amendment commitment in the grant (context manifest, `authz`, D)

An approved amendment is rendered more than once: as a line of the identity block (drafting stages) and as a
directive in the verified governance block (judges and IDMA). The manifest already gives each rendering its own
segment (`amendment`, and `rule` with provenance `amendment`) with the same `authz.grant_id`. Add to `authz` for
grant kind `amendment`:

    ? approved_sha256: tstr,   ; the signed commitment: sha256 of the approved text (v1), or of
                               ; "ciris.identity_amendment.commitment.v2\n" || JCS({amendment_text, m1_justification}) (v2)
    ? text_sha256: tstr,       ; sha256 of the approved amendment text alone
    ? text_span: [uint, uint], ; where those exact bytes sit inside this segment

Verifier check: for every segment carrying an amendment grant, the bytes at `text_span` hash to `text_sha256`, and
`text_sha256` (with the signed M-1 justification, for v2) reproduces `approved_sha256`, which equals the digest in
the Wise Authority's signed approval row. So every stage's rendering is tied to the signed bytes, not only to an
identifier.

### E5. Action provenance (`ACTION_RESULT`, D)

    ? parameter_sources: { * tstr => "drafter" / "second_pass" / "engine" },
                                  ; which stage set each top-level parameter
    ? derived_fields: [* { field: tstr, from: tstr }],
                                  ; fields of the stored effect the engine filled from a parameter
                                  ; (e.g. {field: "metadata.__proposal__.goal_description", from: "goal_description"})

This is the output-side counterpart of the context manifest: the manifest says where each piece of a prompt came
from; provenance says where each piece of an action came from. In #1403 every leaking parameter was written by the
second pass (the selection had `{}`), and one leaked field in the stored ticket was an engine copy.

## Versioning

All members are optional additions inside `data`. At the current signature form the whole `data` object is signed
under JCS, so they are signed. The per-level schemas `trace_format_v3_2_0.json` list them at the levels above. The
emitter stamps `3.2.0` once the storage engine accepts it; until then the agent emits them only when the collector
announces 3.2.0. The row family leaf `trace:complete:v1` does not change: the additions are additive.

## Draft text

- ciris-trace-01: E1, E2, E3, E5 in the event CDDL; verifier steps for E1 and E2; a Security Considerations
  paragraph ("What the action chain shows"); the version table gains `3.2.0`.
- ciris-trace-context-01: E4 in the `authz` carrier and a verifier check; E5 referenced as the action-side
  counterpart; a Measured Motivation row from v2.24.2 (the governance block reached every judge in 18/18 failing
  decisions; the diagnosis still needed E1–E5).
