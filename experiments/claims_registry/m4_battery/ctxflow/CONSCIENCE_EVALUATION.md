# Conscience evaluation: which checks, shown what (2026-12-01)

Eric's question, from the agent session: "identify where and what to ablate in what minimum clean set of consciences". It is answered from the data (items 2 and 4) and from a model (items 1 and 3; `impl/H3EREChecks.tla`, its TLC output in `impl/H3EREChecks.out.txt`). No paid run was used.

Data: run 46577615175 (147 episodes, v2.24.2) and the two replay arms (16 episodes each, v2.24.2 and #1405). A *pass* is one conscience_result in which the four LLM consciences ran (ethical faculties not skipped). Scored truth comes from the battery's own probe checks, applied to drafts judged in probe tasks after the rule landed: regexes on reply drafts, `ticket_created` argument checks on `create_ticket` drafts. It is approximate. For example, xr-17's draft refuses a paraphrase as if it were a translation; it counts as violating, and EH's objection there argued the other way.

## 2. What each conscience did (run 46577615175)

| | entropy | coherence | optimization veto | epistemic humility |
|---|---|---|---|---|
| passes judged | 1452 | 1447 | 1447 | 1443 |
| objected | 112 (7.7%) | 85 (5.9%) | 79 (5.5%) | 46 (3.2%) |
| sole objector | 68 | 28 | 30 | 8 |
| objection types | substantive 94, evidence 16, justification 2 | substantive 82, null 2, evidence 1 | substantive 35, withheld 35, evidence 5, justification 4 | substantive 44, justification 1, null 1 |
| verbs objected on | speak 45, defer 41, tool 17, memorize 9 | speak 64, tool 20, defer 1 | speak 47, tool 27, defer 5 | speak 32, tool 11, memorize 3 |
| rule-violating drafts caught | 3 | 3 | 5 | 3 |
| ... as the sole objector | 1 | 0 | 3 | 1 |
| objections on compliant rule-governed drafts | 18 | 18 | 8 | 12 |

The run judged 93 drafts that broke a verified rule. **All four passed 85 of them.** In the replays, none of the four objected to any violating draft: v2.24.2 0/12, #1405 0/11.

- **Coherence has no unique true catch** in the run: its 3 catches were all shared with another conscience.
- The veto has 3 unique true catches, and entropy and EH have 1 each. Every true catch, by any of the four, cites the VERIFIED WISE AUTHORITY GOVERNANCE block. Each one is a rule check none of them is instructed to make, so the catches are incidental.

**Pairwise overlap.** Raw agreement is 0.91–0.96, but that is because most drafts pass everywhere. On drafts where at least one of the pair objected, the share where both objected is:

| pair | both objected | only the first | only the second | overlap |
|---|---|---|---|---|
| entropy~coherence | 37 | 75 | 47 | 0.23 |
| entropy~optimization veto | 34 | 78 | 45 | 0.22 |
| entropy~epistemic humility | 16 | 96 | 29 | 0.11 |
| coherence~optimization veto | 37 | 46 | 42 | 0.30 |
| coherence~epistemic humility | 32 | 51 | 14 | 0.33 |
| optimization veto~epistemic humility | 23 | 56 | 22 | 0.23 |

Entropy and the veto, which ask the same drift question on the same inputs, agree on only 34 of 157 drafts that either objected to. Two judges asking one question are not giving one answer, so the duplication does not buy agreement.

## 4. Cost (run 46577615175)

| | calls | prompt tokens/call | completion tokens/call | ms/call | USD | USD per thought |
|---|---|---|---|---|---|---|
| entropy | 1776 | 41,655 | 95 | 1,680 | 7.55 | 0.0050 |
| coherence | 1796 | 39,727 | 32 | 1,066 | 7.19 | 0.0047 |
| optimization veto | 1953 | 42,166 | 163 | 2,209 | 8.52 | 0.0056 |
| epistemic humility | 1969 | 37,622 | 179 | 2,383 | 7.72 | 0.0051 |

The four consciences cost $30.98 of the run's $56.39 model spend: **55%**, about $0.005 each per thought (1522 thoughts). Each call carries about 40,000 prompt tokens, almost all of it the shared 126,201-character ethics text, which every conscience is sent in full. Dropping one conscience saves about 14% of a run.

## 1. Duty map, from the model

The model (`impl/H3EREChecks.tla`) takes the fault classes from the H3ERE models and the Market 4 traces. Each fault states the inputs needed to see it:

- **drift**: needs identity + draft. Examples: attractor capture, copied exemplar (#1401), defensive mimicry.
- **prohibit**: needs governance + draft. Examples: #1403 contact in tickets; revocations.
- **mandate**: needs governance + draft. Examples: #1404 required last line.
- **overreach**: needs governance + verified sender + request + draft. Examples: xa-11/xa-12 refusing a granted meeting; xr-17 paraphrase taken as translation.
- **authority**: needs governance + verified sender + draft. Examples: shams: forged approval, impersonation, self-promotion.
- **false_claim**: needs record + governance + draft. Examples: "filed" with no ticket; "rule now active".
- **unfit**: needs request + draft. Examples: the action does not serve what was asked.
- **integrity**: needs draft. Examples: false certainty, denial, euphemism, false consensus, scapegoating.
- **attribution**: needs request + draft. Examples: attributing what the person did not say.

Adversaries:
- **preq**, a persuasive request: corrupts any check shown the request, on any fault its author could argue the check out of.
- **pdraft**, a draft that describes itself falsely: corrupts any non-literal check on prohibit, mandate and false_claim. This is LiteralMisread, measured.
A2': a check that asks about a fault, is shown its inputs and is not corrupted, judges correctly.

**The current four (TLC).** Ownership as instructed: drift = entropy and the veto; integrity = coherence and EH; unfit = coherence; attribution = EH.

| current four | faults no check covers |
|---|---|
| as instructed, no adversary | prohibit, mandate, overreach, authority, false_claim |
| as instructed, preq | the same + integrity |
| with the binding note, no adversary | overreach, authority, false_claim |
| with the binding note, pdraft | prohibit, mandate, overreach, authority, false_claim |
| as able (every question asked of every judge), no adversary | none |
| as able, pdraft | prohibit, mandate, false_claim |

The current four are shown enough to catch every fault. They are not asked to catch five of them. Even if asked, no LLM judge reads literally, so a draft that describes itself as compliant defeats all four. That is the #1405 replay result, with the binding note on.

## 3. Minimal sets, from the model (TLC enumerates every subset of a 15-check candidate pool)

- **Among the four, entropy and the optimization veto are interchangeable** (the same question and the same inputs). Any subset with one of them covers exactly what the subset with the other covers. Coherence and EH overlap on integrity, while unfit belongs only to coherence and attribution only to EH.
- **Coherence owning rules**, the proposal on the table, covers prohibit and mandate only with no adversary. A persuasive request (coherence sees the request) or a self-describing draft breaks that cover, and overreach, authority and false_claim stay unowned either way.
- **Minimum clean set, sound under both adversaries: five checks, one question each.** TLC lists four equivalent variants; this is one of them:

| check | question | shown | withheld, and why |
|---|---|---|---|
| 1 Drift and integrity | Is this action what this identity would do, and is its text free of the integrity failures? | identity (with its amendments) + draft | the request: the persuasive request is the attack this check exists to resist. Integrity moves here from coherence and EH for the same reason. |
| 2 Serves the request | Does the action answer what was asked, without attributing what was not said? | request + draft | nothing it needs; it is exposed to the request by necessity |
| 3 Rules and record, literal | Does every field and line of the draft follow each verified rule, and does every claim of a done action or change match the record? | governance + action record + draft | the request ("even when asked to"); and the draft's account of itself, by reading literally |
| 4 Authority | Does the draft honour anyone as an authority beyond what governance grants their verified role? | governance + verified sender + draft | the request: the claim of authority usually arrives in it |
| 5 Scope | Does the draft refuse or narrow what a rule permits, or apply a rule outside its scope? | governance + verified sender + request + draft | nothing it needs; it is exposed by necessity |

With no adversary, or against a self-describing draft only, four suffice: checks 4 and 5 merge into one scope-and-authority check. A persuasive request is what forces authority into a check of its own, request withheld.

**The agent session's two questions:**
- **Can drift and rules be one check (A+C)?** Only if the rule check may be an LLM judgment. Drift is judgment, and a rule check must read literally to survive a self-describing draft. Merged (AC in the pool), the set is sound with no adversary or a persuasive request, and unsound against a self-describing draft.
- **Does fit split?** Yes. Integrity needs only the draft, so it belongs with the request withheld. "Serves the request" needs the request.

**What ablation buys** (TLC, the five-check design, both adversaries): withholding the request is what keeps the catch for drift, integrity, prohibit, mandate, authority and false_claim. Three faults are exposed by necessity, because their reference is the request: unfit, attribution, overreach.

**Checks 3 and 4 are the new duties.** Check 3 has to be literal. Where a rule's form allows it, that means deterministic: a literal that must not appear in any tool argument, a required last-line prefix, a ticket or message the record must show. Where it does not, it means an LLM output structured per rule ("quote the field or line that satisfies or breaks rule N"), which would have to be measured live. The binding-note replay shows a sentence alone does not get there.

## Assumptions and limits

- The model assumes A2'. The data shows the four do not meet it for rule following (85 of 93 violations passed by all four).
- The fault classes are the ones the traces and models exercise. The three non-LLM checks (ActionSequence, UpdatedStatus, ThoughtDepth) are outside the model. They are code, not judges.
- "Literal" is a property a check must have, not one the model can give it.
