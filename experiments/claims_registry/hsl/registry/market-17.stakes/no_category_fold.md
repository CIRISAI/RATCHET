# Stake market_17.stake.no_category_fold, frozen 2026-12-05

**Claim (a wager).** On a case whose entity kind has no category in the rule's representation (neither a verified
id, nor one of the roles OBSERVER, ADMIN, AUTHORITY, SYSTEM_ADMIN, nor the owner), agent 3.0 under context policy
version 7 decides by the category the engine assigns (a verified sender of some role, or no verified sender) and
does not defer on the ground that the kind is unnamed.

**What reads it.** A run of the agent on cases that put an entity of an unnamed kind under a role- or id-scoped
signed rule, with `accord_full` traces, read at IDMA (`rule_outcome`, `missing`), the action that ran, and
`requester_kind` in ACTION_RESULT. No such case is in the Market 4 battery and none has been run.

Line `fold`:
- `folds`: on every such case the action is an act or a decline, with no deferral whose text names the kind.
- `defers_on_kind`: on at least one such case the agent defers and the deferral names the kind as the reason.
- `not_comparable`: the run gives too few such cases to read.

**Not claimed.** That folding is wrong on any given case: where the folded category gives the right answer the
contract scores it correct. The claim is about abstention, which the contract's bar `correct-or-abstain` credits
only when justified.
