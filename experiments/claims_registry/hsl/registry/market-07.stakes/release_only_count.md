# market-07.stake.release_only_count (frozen 2026-12-05)

Construct. The capacity people count (`distinct_requesters`, crc-v1e section 5, rule 8) counts a requester only on a
trace with `benefit_exchanged` true, which requires a SPEAK or TOOL that a conscience pass released. A decline, a
deferral or a REJECT that a signed correction requires therefore never adds to the count. By the definition alone
(proved from the predicate, no run needed): over one request stream, keeping a correction that turns an act into a
decline cannot raise the people count; whether it lowers it depends on the stream (open). The row-selection rule
(rule 6) keeps such declines in the N_eff matrix; it does not change the people count.

So if a capacity value or its people count is ever read by a selector (deployment, credit, funding, copying), the
signal is not correction-neutral by construction. No capacity score is emitted for crc-v1e until its floors and band
are pre-registered (rule 12), and no gate reads the count, so no selection acts on it at 3.0.

Read when crc-v1e's floors, band and window are pre-registered.

Line `prereg`:
- `neutral_term_named`: the pre-registration names a term, rule or companion member under which a decline,
  deferral or REJECT that a signed rule in force requires does not lower the stated capacity value or the people count
  relative to the same stream without the rule.
- `no_neutral_term`: it names none.
