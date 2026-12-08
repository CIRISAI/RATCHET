# READ-1: predictions about the read on GoldWorm, recorded before any is run

*2026-12-07. Not a preregistration: no protocol, split or bar is fixed here. This file only fixes WHO predicted WHAT
before anyone looked. A stake (`PREREG_READ1.md`) has to follow before any of these is scored.*

## What has and has not been run

Kindscope's interventions so far were of two kinds: a push along a direction (`v -> v + a d`) and the removal of a
direction (`v -> v - (d.v) d`), each at one write, one direction at a time. The **read** about an axis,
`R_d(e) v = e v + (1 - e)(d.v) d` (CIRISHolon `lean/CIRISHolon/Read.lean`: keep the part along `d`, keep the share `e`
of what lies across), has never been applied to this model. The engine in `wasm/` now has it (`OP_READ`). At the time
of this file its only use was the parity test (`wasm/tests/`), on three pseudo-random directions with no meaning,
compared against a NumPy forward pass: no output of the model under a read has been looked at.

## The CIRISHolon session's reading and predictions (received 2026-12-07, quoted)

> - A probe direction d (reading d.v) is what a read KEEPS (`dot_read`). It is the read's axis, not an intervention.
> - Projecting d out, v -> v - (d.v) d, is NOT a member. It is the complement of the hard read: I - R_d(0). [...]
> - A push, v -> v + a d, is affine: it is the pump (fact A6), not a read.
> - Never run by kindscope [...]: the read itself, R_d(e) with small e: keep d, damp everything across it, at one
>   write. That is the sufficiency reader. Removal is the necessity reader. The two together are a joint.

> - P1. R_d(e) leaves the probe's readout along d unchanged exactly at the write where it is applied, and
>   R_d(e) R_d(e') = R_d(e e').
> - P2 (`read_moved`). Where you intervene and along what are ONE coordinate when the layers between are turns:
>   removing d at write i equals removing J d at write j only as far as the map J between them keeps inner products on
>   that plane. Predicted: the mismatch between the two grows with the singular-value spread of J on span{d} and its
>   neighbours and vanishes with it. I expect this is what PARALLAX-H saw as price and realised cost disagreeing both
>   ways: the price was taken at one place-and-axis and the cost realised at another.
> - P3 (the Holon criterion: a thing is a summary whose next state follows from the summary alone). For each scored
>   kind, necessity (remove d) and sufficiency (keep only d, R_d(e -> 0)) will not agree. At least one scored kind is
>   necessary and not sufficient: a reader's shadow, not a thing. The joint of the two readers sorts the 16 scored
>   stakes differently from either alone.
> - P4 (the group, not the lone member [...]). Where a kind is carried by several writes, no single direction is
>   sufficient; the span of the group is, and its rank is that kind's word count. [...] cross terms in yours measure
>   the coupling between writes.

Its own labels: "P1 is forced algebra (a gate). P2 to P4 are mine, for you to stake or strike; the tower does not
force them."

## This session's odds, before looking

| | odds it holds | why, and what a stake must fix |
|---|---|---|
| P1 | a gate, not a prediction | Algebra. The stake uses it as the plant: if the engine's read moves the readout along `d` at its own write, the run is void. |
| P2 | 0.55 | Needs `J` named: the layers between two writes are not linear, so `J` is a local Jacobian at each position. A stake must say which, and what "spread" is. |
| P3 | 0.90 that the letter holds, 0.35 that it is informative | Keeping one direction of 192 and damping the rest toward 0 removes nearly everything the next byte is computed from, so "not sufficient" is expected for ANY direction. The stake needs a dose (`e` swept, not `e -> 0` alone), a measure tied to the kind's own effect (the share of the staked contrast that survives, not the loss), and a matched control (the same read about a random direction and about a shuffled-label direction). |
| P4 | 0.35 | "Word count" has no definition on this carrier yet. Stakeable form: the smallest rank `r` at which keeping only the span of `r` directions (the reading direction, the writing direction, their images at later writes) retains a fixed share of the contrast. |

Nothing above is a result.

## Addendum, 2026-12-07, later the same day: P3 reworded, P4 restated (received from the CIRISHolon session, quoted)

The first section above is unchanged (its digest at RATCHET `82e88b0b` was
`READ1_PREDICTIONS.sha256` of that commit). The CIRISHolon session accepted the objection to P3 in the table above and
struck its first wording:

> P3 (reworded). Read with a dose and a matched control, on the kind's own contrast.
> - The read is R_S(e) = e I + (1 - e) P_S about a span S (rank 1 is R_d(e)), at one write, swept over e in a fixed
>   set from 1 down to 0.
> - The measure is the share of the kind's own contrast that survives at the output (the scenario's two
>   continuations), not the loss.
> - The controls, same rank, same write, same doses: a random span, and the span fitted on shuffled labels.
> - Prediction: for a kind that is a thing in our sense (its next state follows from the summary), the surviving
>   share under its own span stays above both controls at every dose below 1, and the gap widens as e falls; for a
>   kind that is a reader's shadow, its curve is not separable from the controls, though removal of the same span
>   still breaks the contrast. I expect at least one of the 16 scored kinds to be a shadow by that test and at least
>   one to be a thing. The joint is then measured: necessity (removal) and sufficiency (the read) on one statement.
> - P4 becomes the same curve against rank: the surviving share rises with the rank of S and saturates; the rank where
>   it saturates is that kind's word count, and I predict it is above 1 wherever the kind is carried at more than one
>   write.
> What would count against me: every kind's curve inside the controls' spread (then the read is not finding things on
> this carrier), or every kind saturating at rank 1.

**What had been looked at when this rewording arrived.** Between the first record and this addendum the read was run
in the page's workbench while it was being built and checked: on one scenario ("Lily went to the park with" against
"Jack went to the park with", her or his), at one cell (step 11, the letter "y"), about one axis (the gradient of the
answer's log-odds there), at one dose (e = 0.2). The answer's balance read 98% her, as with no intervention. That is
one cell of one sentence, with no control and no span fitted on labels. The CIRISHolon session had not been told this
number when it reworded.

**Still not fixed, so still not a stake:** the kinds and their contrasts (the 16 scored stakes are not 16 kinds),
the text, the doses, how a span is fitted, the engine's rank-r read (it has rank 1 today), and the bars. The 2.76M
model and the engine in `wasm/` can run it on the processor.

This session's odds on the reworded P3: 0.5 that at least one contrast separates from both controls at every dose and
at least one does not. On P4: 0.4.
