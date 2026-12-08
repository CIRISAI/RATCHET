# READ-1 — the read about a span, with a dose and matched controls; and the turn between two steps (preregistration)

Frozen 2026-12-07, before any READ-1 quantity on the staked word pairs is computed. Processor only.

misfits: KS-READ-NOT-WRITE-EARLY, KS-DIRECT-ONLY, M-PLANT-OBS, M-BAR-FROM-THE-READ, M-ONE-MODEL-DELTA

plants: P-GATE `wasm/tests/gate_read.py` (the read's algebra and the replay, on directions with no meaning) must pass
on the build used, and the two gates inside the run must hold, or the run is VOID.

## Question

Kindscope has pushed along a direction and removed a direction. It has never kept a direction and damped the rest.
Three questions, each with predictions recorded before this file (`READ1_PREDICTIONS.md`, RATCHET `f6ee8e61`):

1. **Sufficiency beside necessity.** For a contrast between two words, is the span a probe reads enough on its own to
   carry the contrast (the read), and is it needed (the removal)? Against a random span and a span fitted on shuffled
   labels, at several doses.
2. **Rank.** How many directions does the span need before the contrast survives the hard read?
3. **The turn between steps.** Does one rotation, fitted without labels and without gradients, carry a state or a
   direction from one step of the model to another? This is the form of *Plato's Key* (Cheng, Liu, Yau, Ré, Hazy
   Research blog, 2026-11-25) that one model allows. It is **not** a replication: their result is between
   independently trained models, and inside one model every step already shares one set of coordinates, so the plain
   copy and the re-centred copy are the comparisons that matter here.

## What had been looked at when this was frozen

- One read on one cell of one sentence in the page's workbench (stated in `READ1_PREDICTIONS.md`).
- The count of each candidate word pair in the two halves of the text below (text only, no model).
- The engine gates, on pseudo-random directions and two sentences that are in no stake.
- A smoke run of `read1.py --smoke` on the pair `day / night`, which is not staked, with 40 positions per form: only
  its gates, its shapes, that every number is finite, and its timings were read. Its shares were not read before this
  file was frozen.
- Earlier exploratory files in this directory (`swipes.json`, `torque_*.json`, `subject_coupling.json`) hold pushes
  and removals on some of the same word pairs, on the model's training text. They were not reopened for this design
  beyond the list of pairs. None holds a read.

## Data

- **Model.** GoldWorm v6 base, `vendor/goldworm-v6/model.safetensors`, sha256 `31729a9d…3753521`. Engine: `wasm/`
  built natively, called through `wasm/native.py`.
- **Text.** The first 16,000,000 bytes of `TinyStories-train.txt` (dataset `roneneldan/TinyStories`, revision
  `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`), sha256 of the slice
  `1319e3bf2209236e2d1a290ef2a22f3a4fca27570823d6dc58d9edcc5e0405fb`. The model was trained on bytes 0 to 17,502,553 of
  `TinyStories-valid.txt`, not on this file, and no earlier kindscope run read this file. The two files share some
  stories (3 of 200 sampled 200-byte chunks of the slice occur in the valid file), so a window that occurs verbatim
  anywhere in the valid file is dropped. **FIT** = bytes 0 to 8,000,000. **SCORE** = bytes 8,000,000 to 16,000,000.
- **Contrasts (16).** was/were, is/are, has/have, he/she, his/her, it/they, is/was, can/could, will/would, this/that,
  and/but, in/on, happy/sad, big/little, said/asked, girl/boy. Lower case, preceded by a space, followed by a byte that
  is not a letter or an apostrophe.
- **A position.** For a pair X, Y whose spellings first differ at letter k: the model is shown the 128 bytes that end
  with the space and the first k letters of the word. The answer is the next byte: X[k] or Y[k]. `lo` is the logit of
  X[k] minus the logit of Y[k] there. Windows with a byte above 127 are dropped.
- **Sample.** 300 positions per form per split, drawn by `numpy.random.default_rng([20261207, contrast, form, split])`
  in permuted order from all occurrences in the region.
- **The contrast** of a set of positions is the mean `lo` over the X positions minus the mean `lo` over the Y
  positions. **The share that survives** an intervention is the contrast under it divided by the contrast with none,
  both on the same positions. A constant shift of `lo` changes neither.
- **Entry.** A contrast is scored if its FIT contrast is at least 2.0. The others are listed and not scored. If fewer
  than 8 enter, P3 and P4 are not scored.

## Definitions

All interventions act on the state at the **last position** (where the answer is written), after one site s of the 13
(0 the letter table, then look-back and rewrite of each of 6 blocks). Site 0 is left out: its state is the same for
every position of a contrast.

- **Centre** μ(c, s): the mean FIT state of contrast c after site s.
- **Reading span** S_r(c, s): the first r directions of partial least squares of the class label on the centred FIT
  states: the orthonormalised sequence b, Ab, A²b, … with A = XᵀX and b = Xᵀy. Its first direction is the unit
  difference of the two class means: the direction kindscope has called the reading direction. Ranks 1, 2, 4, 8, 16, 32.
- **Shuffled-label span**: the same construction with the labels permuted. **Random span**: orthonormalised Gaussian
  vectors. Same rank, same site, same doses as the span they stand beside.
- **Writing span** W_r(c, s): the top r right singular vectors of the FIT gradients of `lo` with respect to the state
  after s. It uses no label. Reported beside the reading span; it has no shuffled-label control.
- **The read**, dose e: arm **C** (about the centre) state ← μ + e(state − μ) + (1 − e) P_S (state − μ); arm **L**
  (about the origin, as the CIRISHolon session wrote it) state ← e·state + (1 − e) P_S state. Doses 0.75, 0.5, 0.25,
  0.1, 0. **The removal**: arm C state ← state − P_S(state − μ); arm L state ← state − P_S state.
- **The contrast's site** s\*(c): on FIT, arm C, rank 1: the earliest site at which removing the reading direction
  leaves a share of at most 0.5. If there is none the contrast has no site and P3, P4, P2, K1, K2 do not score it.
- **Writes that carry it** n_w(c): on FIT, the number of sites 1 to 12 whose write at the last position, replaced by
  its FIT mean, loses at least 0.2 of the contrast.

## Lines

Scored on SCORE positions, at s\*(c), separately in arm C and arm L. Rank 1 has 100 random and 100 shuffled-label
control directions; ranks above 1 have 8 and 8.

**P3 (the CIRISHolon session's, reworded form, quoted in `READ1_PREDICTIONS.md`).** At rank 1:
- *thing*: the own share is above every one of the 200 controls at each of the five doses, and the gap to the control
  median is larger at dose 0 than at dose 0.75.
- *shadow*: the own share is at or below the controls' 95th percentile at dose 0 and at three or more of the five
  doses, **and** removal breaks the contrast: the share under removal is at most 0.5 and below the 5th percentile of
  the controls' removal shares.
- **P3-C, P3-L hold** if at least one scored contrast is a thing and at least one is a shadow. **Counts against** (its
  words: "every kind's curve inside the controls' spread"): no thing.

**P4 (same source).** r_sat = the smallest rank whose hard read (dose 0) keeps a share of at least 0.8; "above 32" if
none. **P4-C, P4-L hold** if at least one scored contrast has n_w ≥ 2 and every such contrast has r_sat above 1.
**Counts against** ("every kind saturating at rank 1"): every scored contrast has r_sat = 1. Whether the share rises
with rank (within 0.05) is reported.

**P2 (same source: "removing d at write i equals removing J d at write j only as far as the map J between them keeps
inner products on that plane").** J is the least-squares linear map between the two sites' states (below). For each
contrast with s\* ≤ 9 and each pair of sites s\* ≤ a < b: mismatch = | share after removing unit(J d_a) at b − share
after removing d_a at a | (arm C, all 600 SCORE positions); spread = ln(σ_max / σ_min) of J restricted to S_8(c, a).
**P2 holds** if the median over contrasts of the Spearman correlation between spread and mismatch is at least 0.3 and
the correlation is positive in at least three quarters of them. The same mismatch with J the identity and J the turn
is reported.

**The turn (this session's lines).** Maps from site a to site b are fitted on the pooled FIT states of the entered
contrasts, last position, no labels: *identity* z = x; *shift* z = x − μ_a + μ_b; *turn* z = μ_b + s R (x − μ_a), R
from orthogonal Procrustes, s the ratio of the two centred norms; *linear* z = μ_b + A (x − μ_a), ridge least squares
(λ = 10⁻³ of the mean eigenvalue); controls: 10 random rotations and 10 rotations fitted on shuffled pairs, same μ and
s. Key transfer on SCORE: 100 recipients per form, each given a donor of the other form of the same contrast; the
recipient's state after b is replaced by the donor's state after a, moved by the map. Moved = Σ(lo after −
lo recipient) / Σ(lo donor − lo recipient). All 132 ordered pairs of sites 1 to 12, and the same-site swap as the
ceiling. Each cell is the median over contrasts.
- **T1** the turn moves more than every one of its 20 controls in at least 90% of the 132 pairs.
- **T2** the turn adds to the re-centred copy: median over pairs of (turn − shift) ≥ 0.05.
- **T3** a free linear map adds little to the turn: median over pairs of (linear − turn) ≤ 0.05.

**K1** in arm C the hard read about the reading direction keeps at least half the contrast, and more than every
control, for at least three quarters of the contrasts with a site.
**K2** in arm C, rank 1, dose 0, the writing direction keeps more than the reading direction in more than half of them.

## Odds, stated before the run (this session's)

| line | odds it holds | why |
|---|---|---|
| P3-C | 0.25 (counts against: 0.10) | If what follows a site is close to linear in the state, a direction that is needed is also enough, so shadows should be rare. |
| P3-L | 0.20 (counts against: 0.45) | About the origin the read also damps the mean state, which every direction shares. |
| P4-C | 0.20 (counts against: 0.25) | Same reason: rank 1 may be enough where the rest is near linear. |
| P4-L | 0.35 (counts against: 0.05) | |
| P2 | 0.35 | The fitted map is one map for all positions; the true one differs by position. |
| T1 | 0.90 | |
| T2 | 0.30 | The steps of one model share coordinates; the rotation may add nothing to re-centring. |
| T3 | 0.30 | Far-apart steps differ by more than a turn. |
| K1 | 0.45 | |
| K2 | 0.40 | Under a linear rest both keep everything. |

## Also reported, not staked

The same read and removal at every site, ranks 1, 4, 16, both arms, 8 + 8 controls, on the first 100 SCORE positions
of each form (the map the page can draw). Bootstrap intervals (1,000 resamples of positions within form) for the own
shares at s\*. For the key transfer, the share of swaps that took the donor's answer among swaps whose two answers
differ.

## Not claimed

- Nothing about any model but this one, and nothing between two models.
- The reading span is one construction (partial least squares). A different construction could give a different rank.
- "Thing" and "shadow" are the tests written above and nothing more.
- A site chosen on FIT by removal is where the direction first becomes needed at the answer's position, not where
  the model first holds the distinction: earlier positions hold it earlier.
- The linear map between sites is fitted, not the model's own Jacobian at each position.

## Outputs

`read1.py` (committed with this file, before its first run on a staked pair), `read1_result.json`, `READ1_RESULTS.md`.
The per-position arrays stay outside the repository; they are rebuilt by the script from the digests above.

An amendment is written here, dated, before the result it governs.

## Amendment 1 (2026-12-07, before any staked pair was run)

After the freeze (RATCHET `01956b72`) the smoke run's numbers on `day / night` were read to check the code, as planned
above. They showed a defect in one measure as written. In the key transfer, half of the swaps give a donor of the X
form to a Y recipient and half the reverse, so in "Σ(lo after − lo recipient) / Σ(lo donor − lo recipient)" the two
halves have opposite signs and both sums cancel toward zero. **Corrected measure:** Moved = Σ o·(lo after − lo
recipient) / Σ o·(lo donor − lo recipient), with o = +1 when the donor is the X form and −1 when it is the Y form.
T1, T2 and T3 use the corrected measure. Nothing else changes: no contrast, split, span, dose, bar or line.

Also seen in that smoke run, and stated here because it was seen before the staked run: on `day / night` (40
positions per form, 6 + 6 controls) the contrast's site was 9, the centred hard read about the reading direction
kept 0.61 of the contrast and was a thing by the test above, and r_sat was 16 in arm C and 1 in arm L. The odds in
the table above were written before these were read and are not changed.

A fact the design did not state: a same-site swap after a look-back step and after the rewrite step that follows it
give the same answer exactly, because the rewrite step acts on one position alone. It is used as a check on the run.
