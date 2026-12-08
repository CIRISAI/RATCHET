# FOLD-2 — the fold as found after step 12, read per scenario, and linear patches (preregistration)

Frozen 2026-12-08, before any model run on the text named under Data. Processor only.

misfits: KS-PARTIAL-WORSE-THAN-COLLAPSE, KS-DIRECT-ONLY, M-PLANT-OBS, M-BAR-FROM-THE-READ, M-ONE-MODEL-DELTA

plants: the five gates under Gates must hold on the staked run, or the run is VOID.

## Question

Eric Moore, 2026-12-08: "visualize gold worm as a series of concepts folded together (badly) and test how to clean it
up, fix the fold to be fit for purpose per HSL. So define HSL scenarios for all the children's stories, test the
rotations".

READ-1 read one word pair at a time. This stake reads them together, at one step of the model:

1. **The fold as found.** Many choices are written into one 192-wide state. For each reader, what happens when the
   other things are dropped: the ones the stories decide together with it, and the ones the stories decide apart from
   it? A fold that fits its purpose lets a reader drop what the stories say is independent of it.
2. **A linear patch.** Is there one linear map, applied after one step, that makes the independent things unreadable
   to each other, at a price the next byte can bear?
3. **The turn.** Does the rotation fitted between two steps carry a reader's direction from an earlier step to step
   12, by use and not only by angle?
4. **The mirror.** Does reflecting a state through the reader's direction give the other answer with no donor
   (READ-1 owed a measure that separates installing from erasing)?

## Scenarios and joints (text only, fixed before this file)

- **Pairs.** `fold_pairs.json` (sha256 `fef0ef1b8f20b3767cc430490cbc1b9edb8527134af58192d724380167fc368d`): 178
  pairs over 185 words, mined by `fold_mine.py` from the first 16,000,000 bytes of the train file. Two words are a pair when each is among the other's three nearest by the cosine
  of their (word before, word or mark after) counts, neither is the start of the other, and each occurs 700 times or
  more in each half.
- **Scenarios.** `fold_scenarios.json` (sha256 `4afef7d4965276571dc6905db8bfb171935715ea484d2c8348ffda39200d7a17`),
  made by `fold_scenarios.py`: the 41 connected groups of the pairs. In the register each is a thing `kindscope.story.<name>` under the cut `kindscope.goldworm_answer_place`,
  with every joint not measured.
- **Joints between two scenarios, counted from the stories.** For two pairs x/y and u/v that share no word: over the
  stories of that 16 MB that hold x or y, and u or v, with neither count tied, phi is the correlation of [more x than
  y] with [more u than v], counted on 300 stories or more, and z = |phi| √stories. Two scenarios are **held** when
  some pair of pairs has |phi| ≥ 0.15 and z ≥ 5; **independent** when every pair of pairs is counted and each has
  |phi| + 2/√stories < 0.15 (the count could not hide an association of the held size); **undeclared** otherwise.
  Every joint carries the largest |phi| counted. Of 820: 350 held, 225 independent, 245 undeclared. "Held" is a count
  of the stories (which the model is for), not a reading of the model. Much of it is topic, not grammar. Between the
  two halves of that 16 MB the rule gives the same label to 335 of the 342 pairs of scenarios labelled in both.

## What had been looked at when this was frozen

- `explore_fold.py` on the 16 MB slice READ-1 used (already read): the 178 pairs, each at the place where its answer
  is written, every step. 87 entered. In summary: one direction kept alone carried a median 0.91; the
  mirror passed zero for 84 of 87 and reached −0.5 for 33; removing another pair's direction left a median 0.993, with
  the loud cells in two families (he/she with her/his; is/was with will/would); the fitted rotation raised the cosine
  between steps for 93 to 100% of pairs.
- The CIRISHolon session's two checks on that run: the read written with the spread of the states did not land
  nearer 1.00 than the plain read (28 of 87), and the gradient was not along the spread times the direction (0 of 87).
- The geometry of the scenario spans on that run: total rank 65, smallest eigenvalue of their Gram matrix 0.025; the
  exact patch below had singular values to 14 and its first-order form to 3.7.
- **An exploring run of `fold2.py` itself on that same 16 MB slice** (100 positions per form, 300 plain windows), read
  in full before this file was frozen. Its numbers are stated beside each line below, and the bars were set after
  reading them. This stake asks whether they repeat on text nothing has read. An earlier version of the script was
  started on the same slice and stopped before it wrote anything.
- **A review of the design by the CIRISHolon session**, made on the numbers above and not on the code. Taken from it:
  the swap as the measure of harm, the spans drawn through the spread as controls, each drop read whole and protected,
  the stricter independence rule, the text gate, the dose line X2, the lines F1 and F2, the patch at three strengths
  and the sparse patch, the rotation fitted on other scenarios, and the excess a. Its stated expectations: the excess
  explains the shares above 1; the harmful folds are few oblique cells; the sparse patch is cheaper than its random
  turns and the exact one is not. **Not taken, and owed:** a second run with whatever divides by the state's size
  after step 12 held at the unpatched value. The engine has no such intervention.
- Three smoke runs of `fold2.py` on 14 to 30 pairs of the same slice.
- Nothing on the text named under Data: it was downloaded and its digest taken; no model has been run on it and no
  count has been made of it.

## Data

- **Model.** GoldWorm v6 base, `vendor/goldworm-v6/model.safetensors`, sha256 `31729a9d…3753521`. Engine: `wasm/` built
  natively, called through `wasm/native.py`.
- **Text.** Bytes 16,000,000 to 48,000,000 of `TinyStories-train.txt` (dataset `roneneldan/TinyStories`, revision
  `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`), sha256 of the 32,000,000 bytes
  `1969cb9e3f330c6a2adde146433f0667469db4fbbd3dade9f3a1aca555205d01`. No kindscope run has read it. The model was
  trained on `TinyStories-valid.txt`; a window that occurs verbatim anywhere in that file is dropped. **FIT** = the
  first 16,000,000 bytes of the 32. **SCORE** = the second 16,000,000.
- **A position, the contrast, the share left**: as READ-1 (`PREREG_READ1.md`, Data). 200 positions per form per split,
  drawn by `numpy.random.default_rng([20261207, pair, form, split])`.
- **Also measured per job**: the added loss between the two candidate bytes (mean of ln(1 + e^(−s·lo)), s = +1 on
  the first word's positions and −1 on the second's, minus the same with no intervention), and the share of
  positions where lo has the right sign.

## Definitions

Every intervention replaces the state after **step 12** (site 11, the last look-back) at the last position. After
step 12 nothing looks back, so the same replacement at every position is exact position by position.

- **Entry (FIT only).** A pair enters when its FIT contrast is at least 2.0 and erasing its direction after step 12,
  about its own FIT average, leaves at most 0.5 of the FIT contrast. The others are listed with the reason.
- **A pair's direction** d: the unit difference of its two FIT class means after step 12. **Its centre** c_A: its FIT
  average state after step 12. Every read of reader A is about c_A.
- **A scenario's span** Q_H: the left singular vectors, with singular value 0.5 or more, of the matrix whose columns
  are its entered pairs' directions. A scenario with no entered pair has no span and is listed.
- **Own reads** of pair A: keep (c_A + t d), erase (x − t d), mirror (x − 2 t d), with t = d·(x − c_A).
- **The spread** S: the covariance of the entered pairs' FIT states after step 12, each about its own pair's centre.
  **A span through the spread** of rank r: an orthonormal basis of S^½ Z, Z a 192 × r Gaussian matrix. It removes
  about as much of the states' variance as a span the model uses, which a plain random span does not.
- **Scenario reads** of pair A in scenario H: *keep the scenario* c_A + Q_H Q_Hᵀ(x − c_A); *keep it and the held*
  the same with the span of Q_H and every scenario held with H. *Drop the independent, whole*: x − B Bᵀ(x − c_A), B an
  orthonormal basis of [Q_G : G independent of H]. *Protected*: the same with B a basis of (I − Q_H Q_Hᵀ)[Q_G], so A's
  coordinates in its own scenario are not touched. **The fold's cost** for the reader is the protected share minus
  the whole share. The same for the held and the undeclared scenarios. **Controls**: ten spans through the spread of
  the same rank as the whole B, each dropped whole and protected the same way.
- **A cell** (A, G), G another scenario. *Removal*: x − Q_G Q_Gᵀ(x − c_A); what it loses is |1 − share left|; it is
  **loud** when that is 0.1 or more and more than for every one of ten spans through the spread of G's rank.
  *The swap*: x − Q_G Q_Gᵀ(x − c_A) + Q_G Q_Gᵀ(y − c_Y), with y a FIT state at a place where a word of G's first entered
  pair is the answer and c_Y that pair's centre; one donor of each of the two words, drawn per position; **the harm**
  is A's added loss between its two bytes, averaged over the two donors. **Control harm**: the same with one span
  through the spread of G's rank in place of Q_G, same donors. **Net harm** = harm − control harm.
  **Obliqueness** of a cell: |c|√(2(1 − c²)), c the largest cosine between the two scenarios' spans. A pair of
  scenarios **overlaps above chance** when c is above the 99th percentile of 300 pairs of plain random spans of the
  same two ranks.
- **The excess** of a pair: a = share kept alone + share left when erased − 1. It is zero if the contrast is linear in
  the state about the centre. **The linear mirror**: 1 − 2 × the share kept alone.
- **The patches.** Q = [Q_1 … Q_m], G = QᵀQ, and G° = G with every block between two independent scenarios set to
  zero. *Exact*: Δ = Q G⁻¹(G° − G)G⁻¹Qᵀ, the smallest map (Frobenius) for which Qᵀ(I + Δ)Q = G°. *Sparse*: the same
  with only the independent blocks that overlap above chance set to zero. *First-order*: Δ = Q(G° − G)Qᵀ. A patched
  state is x + tΔ(x − c), c the average state after step 12 over every position of 300 plain FIT windows; t = 0.25,
  0.5, 1 for the exact and the sparse patch, 1 for the first-order. **Controls**: five random turns O Δ Oᵀ of each, at
  t = 1. **Price**: the added next-byte loss (nats per byte) over every position of 1,000 plain SCORE windows of 128
  bytes with the patch at every position; 95% interval by 1,000 resamples of windows. **The swap under a patch**, for
  independent cells, exact and sparse at t = 1: the swapped state is patched, and its loss is read against the
  patched state with no swap.
- **The turn.** The scenarios are split in two halves at random. For each earlier step 4, 6, 8, 10 (sites 3, 5, 7,
  9): R is the orthogonal Procrustes rotation from that step's centred states to step 12's, fitted on every second
  FIT state of the pairs of **the other half**, no labels; the control is the same fit on shuffled pairs. The pair's
  direction at the earlier step is kept alone at step 12 about c_A three ways: copied plainly, turned by R, turned by
  the control.

## Gates (the run is VOID if one fails)

- **G-ZERO** the zero patch, through the every-position path, changes no logit by more than 1e-4.
- **G-ALGEBRA** on FIT states the exact patch gives Qᵀ(x′ − c) = G° τ, τ = G⁻¹Qᵀ(x − c), to a relative 1e-8.
- **G-RANDOM** a plain random span dropped leaves a median share between 0.9 and 1.1 over all readers and draws.
- **G-SEEN** the reader's own direction erased leaves a median share under 0.5 on SCORE (the measure can see a thing
  that is needed).
- **G-TEXT** (text only, run before the model reads the staked text; `fold_text_gate.py`): the joint rule run on the
  32 MB of staked text. Of the pairs of scenarios declared held or independent that are also labelled held or
  independent there, 90% or more carry the same label, on 100 pairs or more. If the purpose does not repeat, no line
  about the model is read.

## Lines

Scored on SCORE positions. n is the number of entered pairs. Every line has two branches, `holds` and `fails`; a
line whose set is empty is not scored and fires neither. "Exploring" is the exploring run named above (81 entered).

**The reader alone**
- **S1** 60 or more pairs enter. *Exploring: 81.*
- **N1** the path from step 12 to the two bytes is not linear, and that is where shares above 1 come from: the
  correlation over pairs of the share kept alone with the excess a is 0.5 or more, and a ≥ 0.1 for a third or more
  of pairs. *Exploring: 0.84; 42 of 81; six of the seven pairs kept above 1.2 are among the seven largest a.*
- **M1** the mirror gives the other answer with no donor: its share is below zero for nine in ten pairs or more and
  at or under −0.5 for half or more. *Exploring: 80 and 54 of 81; median −0.57.*
- **M2** the mirror falls short of the linear mirror (its share is above 1 − 2 × kept) for six in ten pairs or more.
  *Exploring: 60 of 81.*
- **K1** the held scenarios carry part of the reader's signal: keeping the scenario and its held scenarios keeps more
  than keeping the scenario alone for half the pairs or more. *Exploring: 50 of 81; medians 0.87 and 0.93.*

**Dropping what the stories decide apart, and together**
- **D1** dropping the independent scenarios whole costs the reader what a same-size span through the spread costs:
  the median share left is no more than 0.05 under the controls' median, and under every one of its ten controls for
  a quarter of the pairs or fewer. *Exploring: 0.876 against 0.881; 8 of 71.*
- **D2** dropping the held scenarios whole costs more than that: the median share left is 0.05 or more under the
  controls' median, and under every control for a third of the pairs or more. *Exploring: 0.44 against 0.53; 34 of
  81.*
- **D3** the fold has a cost even for what the stories decide apart: the fold's cost is 0.1 or more for a third of
  the pairs or more. *Exploring: 33 of 71; median 0.088.*

**Harm under variation (the swap)**
- **X1** the fold follows the stories: the median net harm over held cells is 1.5 times the median over independent
  cells or more. *Exploring: 0.026 against 0.021, a ratio of 1.25.*
- **X2** within the held cells, what a removal loses rises with how strongly the stories hold the two: Spearman of
  the loss with the joint's phi is 0.1 or more. *Exploring: 0.104.*
- **F1** across independent cells, net harm rises with obliqueness: Spearman 0.1 or more. *Exploring: 0.19.*
- **F2** the independent cells whose scenarios overlap above chance carry half or more of the positive net harm.
  *Exploring: 0.52, from 186 of 446 cells.*
- **F3** the harmful folds are few: net harm is 0.05 nats or more in a tenth of the independent cells or fewer.
  *Exploring: 132 of 446.*

**A linear patch**
- **P1** the exact patch at full strength is not cheaper than every one of its random turns. *Exploring: 0.52 nats
  per byte against 0.34 to 0.46; the unpatched loss is 0.76.*
- **P2** the sparse patch at full strength is cheaper than every one of its random turns. *Exploring: 0.45 against
  0.31 to 0.40, with 34 blocks.*
- **P3** the exact patch does what it was built for: in half the independent cells or more the swap's harm under the
  patch is lower than with no patch. *Exploring: 286 of 446; median harm 0.030 to 0.016.*

**The turn, on pairs the rotation was not fitted on**
- **T1** from each of steps 4, 6, 8 and 10 the turned copy keeps more than the plain copy for two thirds of the pairs
  or more, and the copy through the shuffled fit keeps a median under 0.1. *Exploring: 70, 66, 61, 58 of 81; 0.00.*
- **T2** the turn carries the use only in part: from each of steps 4, 6 and 8 the turned copy keeps half or more for
  fewer than a third of the pairs. *Exploring: 3, 8, 16 of 81; from step 10, 39.*

## Odds, stated before the run

| line | odds it holds | why |
|---|---|---|
| S1 | 0.95 | |
| N1 | 0.80 | Seen on the exploring run with half the positions. |
| M1 | 0.70 | The half-or-more bar was 54 of 81; the first exploration, at each pair's first step, had 33 of 87. |
| M2 | 0.70 | |
| K1 | 0.65 | |
| D1 | 0.70 | The two medians were 0.005 apart. |
| D2 | 0.65 | |
| D3 | 0.70 | |
| X1 | 0.15 | The swap's harm was nearly the same whatever the stories say. |
| X2 | 0.45 | On the bar. |
| F1 | 0.75 | |
| F2 | 0.50 | On the bar. |
| F3 | 0.05 | Three in ten independent cells were over the bar. |
| P1 | 0.90 | |
| P2 | 0.08 | The CIRISHolon session expects this one to hold. |
| P3 | 0.70 | |
| T1 | 0.70 | The weakest step was 58 of 81 against a bar of 54. |
| T2 | 0.85 | |

What would count against the reading "one state, many readers, shared by need and not cleanable by one linear map":
D1 failing because independent scenarios cost *more* than same-size spans; P2 holding; P1 failing.

## Named branch, not a line

A pair whose share falls under 0.8 when its independent scenarios are dropped, protected, is **a joint the stories
did not declare**. Each is listed by name. It is a finding about that pair and its text count, not a failure of the run.

## Also reported, not staked

Every cell's share left, harm and control harm, as the median over a scenario's pairs (the matrix the page draws).
The largest cosine between two scenarios' spans, by joint. Loud cells by joint. The price of each patch at each
strength, each pair's own share under it, and the first-order patch beside its turns. The twelve independent cells
with the largest net harm, by name. The first-order pairing of `explore_fold.py` is not repeated.

## Not claimed

- Nothing about any model but this one, any step but 12, or any place but where the answer is written. The place
  where the choice waits is not read.
- A scenario is a group of words that stand in the same places. Nothing is claimed about what they mean.
- "Held" and "independent" are counts of stories under the rule above. A different rule gives different sets.
- A share left under removal cannot tell a leak from a shared carrier: if a reader reads along d, what it loses when
  another span is removed is the part of its own signal inside that span. The swap and the spans through the spread
  are what the lines lean on.
- The swap's control is not matched in size: a donor's state lies mostly inside its own scenario's span, so the swap
  puts more into the state than the control does. Net harm is compared between kinds of cell and against
  obliqueness; its level alone is not a finding.
- At the place where the answer is written, late in the model, part of what a reader reads is the next byte. Two
  scenarios the stories decide apart can share the same two bytes, and a shared direction is then a shared byte.
- That a patch which fails here could not be made to work by retraining what reads after it. No weight is trained.

## Outputs

`fold2.py`, `fold2_report.py`, `fold_scenarios.py`, `fold_text_gate.py`, `fold_register.py` (committed with this file, before the first
run on the staked text), `fold2_result.json`, `FOLD2_RESULTS.md`. The per-position arrays stay outside the repository.

An amendment is written here, dated, before the result it governs.
