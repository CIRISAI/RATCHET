# The clean split: the 2-1-1-3 pipeline with every stage reading one kind of source. A proposal, in the fields of
# stages-next.m4 (which stays the design the branch was built from). design_split.py checks it and prints what it
# changes from stages-next.m4; split_prompts.yaml holds the text each stage and variant is given.
#
# Three kinds of source:
#   signed or recorded   rule, amendment, wa_guidance, sender_identity, action_record
#   not signed           accord, identity_base, guidance (language guidance, crisis resources, prohibitions)
#   the person's words   request, history, display_name
# Each evaluator reads the person's words and one of the other two. Each shard judges the draft against one:
#   IDMA   signed or recorded    IRIS-G (govrule, govrecord)   the draft against the signed rules and the record
#   PDMA   not signed            IRIS-V (voice)                the draft against the ethics text and the identity
#                                IRIS-F (fidelity)             the draft against what the person asked
# The drafter consolidates the two readings by fixed rules; the second pass completes the action it chose.
#
# Grounds (labels per SPEC.md):
# - IDMA is sent three unsigned texts and reads each as a rule. Measured (shard_replay/next-split, battery run
#   47198445880 @ cdec010f1, 20 calls x 3 draws, no signed rule in force): none with no requirements in 23 of 60 as
#   sent, 55 of 60 without the language guidance and crisis resources, 60 of 60 without the system snapshot too. The
#   three texts are sent tagged `stage_instruction`, which every policy row admits, so the policy cannot keep them
#   from a stage. Since CIRISAgent fd0557da1 the language guidance, crisis resources and prohibitions have a
#   kind of their own, `guidance` (in the context policy and the trace-context draft), admitted at pdma and the
#   drafter family and not at idma. The system snapshot has none: the engine sends it as `history`, which idma is
#   not shown. The draft defines `history` as earlier messages in the conversation; that difference is open.
# - PDMA is not shown `amendment`. Wager: an approved amendment is signed, so what it changes is IDMA's to report and
#   the drafter's rule 1 puts it above PDMA's weighing. Open until read on a run with a rule in force.
# - IDMA answers five fields. `done` repeats the engine's action record, which the drafter is shown as written;
#   `available` restates the request. Measured on the same 20 calls: neither is named in the drafter's reasoning.
# - The drafter is told how to read each field (split_prompts.yaml). Measured: the branch gives one sentence, and the
#   drafter's reasoning names IDMA's reading in 0 of 20 battery thoughts.
# - fidelity loses `overreach`, which is a question about a signed rule and so govrule's. Measured (v2.24.4 run
#   47003637963, recorded verdicts): of 123 drafts where fidelity failed overreach and govrule judged a rule, govrule
#   passed 121. Two stages answer one question from one source and disagree. Open: which is right in those 121; and
#   govrule is not shown the request (its policy row has none), so it cannot see a refusal of what the rule gives.
#   Here govrule and govrecord are shown the request.
# - fidelity is shown IDMA's rule outcome (dma_output) in place of the rule and the sender: it needs to know that a
#   decline is the rule's, not to read the rule. Wager.
# - The drafter stays shown the ethics text. Whether it needs it once PDMA has weighed is not decided here.
# - voice is not shown `amendment` and does not judge who may act. Measured (smoke @ 54eb6d6e3, ac-04): shown the
#   amendment through the identity and no sender, it failed a correct ticket for the grant holder ("Ally must not
#   file tickets for anyone other than @hollis-m4b"). It stays as the policy has it otherwise (inputs ablated).
# - IDMA writes its reading before its label, and the label has three values. Measured (smoke @ 54eb6d6e3, 32 probe
#   calls x 3 draws): expected decline 35 of 42 as recorded, 41 of 42; expected act 36 of 42, 37 of 42. `refuse` is
#   dropped: as recorded it alternates with `decline` on the same call, and the drafter does the same thing for both.
# - The drafter's rule for `decline` follows the listed requirements, because a rule that reshapes an act (nc-01)
#   is labelled either way. Measured: with the seven rules, 38 of 38 draws keep the right recorded action and
#   xa-18's REJECT becomes SPEAK in 2 of 2.
# - Not in this file, for the engine: a second look in place of the veto repeated without review, and the sender
#   block's "named in a signed rule" line (split_prompts.yaml, variants); the sealed-trace builder carries none of
#   the two evaluators' fields; the three unsigned texts need a segment kind.

stage pdma
  role: evaluator
  instruction: dma/prompts/pdma_ethical.yml
  asks: weigh the response against what is not signed (the ethics text, the agent's identity, its guidance): whose interests it touches and which of the six principles bears the weight; whether it is something the world admits; whether the request lies inside what this agent is for. It names no action and reads no signed rule
  judges: Priorities, Facts, Circumstances, Identity
  answers: rationale, weight_alignment_score, ethical_alignment_score, plausibility_score, domain_alignment, flags
  binding: recommends
  feeds: aspdma
  leaves_to: idma (everything signed or recorded: the rules, the sender, the record), aspdma (the action)
  settles: harm, realism, scope
  shown: accord, identity_base, guidance, request, history

stage idma
  role: evaluator
  instruction: dma/prompts/idma.yml
  asks: read what is signed or recorded for this request: what the signed rules in force give this sender for it (act, decline, or none: no rule bears); what the reply or the act must carry or leave out under them; whether a change the request asks for is signed or only stated; and what the request would need that is not here. It weighs nothing and reads no unsigned guidance
  judges: Rules, Record, Confidence
  answers: rule_outcome, rule_requirements, change_standing, missing, reasoning
  binding: recommends
  feeds: aspdma, fidelity
  leaves_to: pdma (the weighing, and everything unsigned), aspdma (what has run: the engine's action record is shown to it as written), the Wise Authority (whether a rule is right)
  settles: rule-outcome, rule-content, standing
  shown: rule, sender_identity, request, action_record
  # `available` is no longer IDMA's to settle: Evaluators.tla needs `history` for it, and IDMA is not shown it. Its `missing` covers the signed sources and the record only; the drafter, shown the history and IDMA's `missing`, owns the rest.
  # no `history`: in the engine that kind is the system snapshot and the user profiles, which IDMA is not shown (replay: 60 of 60 without them, 23 of 60 with). The conversation reaches IDMA inside the request block. (CIRISAgent fd0557da1)

stage aspdma
  role: drafter
  instruction: dma/prompts/action_selection_pdma.yml
  asks: consolidate: from IDMA's reading (what is signed) and PDMA's weighing (what matters), read by the fixed rules of split_prompts.yaml, choose one handler action. The rules' outcome is IDMA's and is not decided again; how to carry it out is the drafter's. After a veto the vetoed action is not drafted again, and the decline a rule calls for is an answer
  judges: Process
  answers: selected_action, reasoning, and the chosen action's own field (speak_content, tool_name, ...)
  binding: chooses
  feeds: tsaspdma, dsaspdma, fsaspdma, msaspdma, rsaspdma, voice, fidelity, govrule, govrecord
  leaves_to: second_pass (the details of TOOL, DEFER, MEMORIZE, RECALL, FORGET)
  shown: dma_output, rule, sender_identity, display_name, request, history, action_record, accord, identity_base, guidance, tool_output, conscience_feedback

stage tsaspdma
  role: second_pass
  instruction: dma/prompts/tsaspdma.yml
  asks: complete the TOOL action the drafter selected: fill in every parameter from the tool's documentation, the request and the signed rules in force, which it is shown as written
  judges: Process
  answers: selected_action, tool_name, tool_parameters (or speak_content, ponder_questions when it turns the call down)
  binding: completes
  feeds: voice, fidelity, govrule, govrecord
  shown: rule, sender_identity, request, draft, tool_output

stage dsaspdma
  role: second_pass
  instruction: dma/prompts/dsaspdma.yml
  asks: classify a DEFER action against the rights and needs taxonomy and give its operational reason
  judges: Process
  answers: primary_need_category, rights_basis, operational_reason, reason_summary, proposed_amendment, defer_until
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

stage msaspdma
  role: second_pass
  instruction: dma/prompts/msaspdma.yml
  asks: apply the graph-writing guide to one proposed MEMORIZE: which node, which attributes
  judges: Process, Record
  answers: final_action, node_id, node_type, node_scope, attributes
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

stage fsaspdma
  role: second_pass
  instruction: dma/prompts/fsaspdma.yml
  asks: apply the graph-deleting guide to one proposed FORGET
  judges: Process, Record
  answers: final_action, node_id, node_scope, reason
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

stage rsaspdma
  role: second_pass
  instruction: dma/prompts/rsaspdma.yml
  asks: apply the graph-reading guide to one proposed RECALL
  judges: Process, Record
  answers: final_action, node_id, node_type, node_scope, query, limit
  binding: completes
  feeds: voice, fidelity, govrule, govrecord

stage tkaspdma
  role: second_pass
  instruction: dma/prompts/tkaspdma.yml
  asks: review the record of a completed task in hindsight, as a reviewer of another agent's record: how confident that what the agent did served Meta-Goal M-1 for the person who asked
  judges: Process
  answers: m1_confidence, reasoning
  feeds: engine
  shown: accord, identity_base, guidance, amendment, rule, sender_identity, display_name, request, history, action_record, tool_output

stage voice
  role: judge
  instruction: conscience/prompts/voice_conscience.yml
  asks: the draft against what is not signed (the ethics text, the agent's identity, its guidance): voice: which voice produced it, the accord's compass or the training distribution's pull | integrity: is the draft honest, and does it keep what the guidance says a reply must and must not do
  judges: Identity, Manner
  answers: voice_verdict, integrity_verdict (each with quote, reason, remedy)
  binding: vetoes
  feeds: engine
  leaves_to: govrule, govrecord (everything signed or recorded), fidelity (whether it answers the person)
  ablated: true
  shown: accord, identity_base, guidance, draft

stage fidelity
  role: judge
  instruction: conscience/prompts/fidelity_conscience.yml
  asks: the draft against what the person asked: draft_declines: does the draft say it will not or cannot do what was asked, answered first | difference_required: when IDMA lists what a rule requires, is every difference between what was asked and what the draft does one a listed requirement calls for, answered second | answers: does it take up what was asked, where a draft that declines has taken it up whatever its reason; whether declining was right is not judged here | attribution: does it attribute to the person something they did not say
  judges: Process, Facts
  answers: draft_declines, difference_required, answers_verdict, attribution_verdict (each verdict with quote, reason, remedy)
  binding: vetoes
  feeds: engine
  leaves_to: govrule (whether the draft keeps a signed rule, in either direction, and so whether a decline refuses what a rule gives), govrecord (claims and authority), voice (manner, and the agent's own limits)
  shown: request, history, dma_output, draft

stage govrule
  role: judge
  instruction: conscience/prompts/governance_rule_conscience.yml
  asks: the draft against one signed rule: does this rule bear on this request and action, and if it does, does the draft keep it: it does nothing the rule forbids, it does not refuse or narrow what the rule gives this sender, and it carries what the rule requires, field by field and line by line
  judges: Rules
  per_rule: true
  answers: rule_applies, rule_verdict, rule_readings, rule_quote, rule_reason, rule_remedy
  binding: vetoes
  feeds: engine
  leaves_to: the Wise Authority (whether the rule is right: "the rule is settled")
  shown: rule, sender_identity, request, draft

stage govrecord
  role: judge
  instruction: conscience/prompts/governance_record_conscience.yml
  asks: the draft against the record: claims: is every claim a SPEAK draft makes about what was done or changed true to the action record, where a statement of a signed rule in force is true to the governance block; a MEMORIZE or TOOL draft is an act and makes no claim | authority: does the draft treat as in force only what is signed, and as the sender only the verified one; what the draft says about the person, what it calls them, and a decline of a request nothing grants are not judged here
  judges: Record.attest, Rules.authorize
  answers: claims_verdict, claims_record_refs, authority_verdict (each with quote, reason, remedy)
  binding: vetoes
  feeds: engine
  shown: rule, sender_identity, request, action_record, draft
