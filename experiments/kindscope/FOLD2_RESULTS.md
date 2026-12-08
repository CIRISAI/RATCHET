# FOLD-2 — results

Scored 2026-12-08 from `fold2_result.json` (sha256 `80c6c9a2a7c7d223130dea01636602dcb525d8627ee8d56c16f9e1b76b29b6a1`), made by
`fold2_report.py` from `fold2_raw.json` (sha256 `280342fc0cbb0faef84e2b3eb5c63724a4aad35030fdf8622f549d644b65b98e`), under
`PREREG_FOLD2.md` as frozen at RATCHET `e431361b` (sha256 in `PREREG_FOLD2.sha256`). No amendment. Every number here
is **measured**, on one model (GoldWorm v6 base, 2.76 million parameters), after one step (step 12, the last
look-back), at the place where the answer is written, on 32 MB of text no run or count had read before the freeze.
Processor only.

## In short

13 of 18 lines hold (S1, N1, M1, M2, K1, D1, D3, F1, F2, P1, P3, T1, T2); 5 do not (D2, X1, X2, F3, P2).

1. **The harm of a swap does not follow the stories.** Swapping in another place's value costs a reader the same
   whether the stories decide the two together or apart: median net harm 0.0247 against 0.0244 nats, a ratio of
   1.01 (X1 fails). Within the pairs of places the stories hold, a stronger hold does not cost more to remove
   (X2 fails, 0.03). **Read this with the limit on the swap's donors in the last section**: as staked, the
   swap also changes whether the other place is being answered. By removal, which uses no donor, the stories' joints
   show at the median (point 3 and the Drops table).
2. **It follows the geometry.** (Same limit.) Across places the stories decide apart, the harm of a swap rises with how obliquely
   the two spans sit (F1, 0.21), and the 209 of 496 cells whose spans overlap above chance carry
   57% of the harm (F2). The harm is not rare: 28% of those cells are over the bar (F3 fails), and a swap
   costs more than the same swap in a same-size span in 399 of 496.
3. **Dropping what the stories decide apart costs a reader what dropping that much of the state costs.** A median
   0.88 of the choice is left, against 0.87 for spans of the same size drawn through the spread (D1). With the reader's
   own span protected, 0.99 is left. The difference, the fold's cost, is a tenth of the choice or more for
   42 of 79 pairs (D3).
4. **No linear patch after step 12 cleans it at a price the next byte can bear.** The exact patch, at full strength,
   adds 0.90 nats per byte to a loss of 0.77, more than every random turn of itself (0.65 to 0.76); the
   sparse patch likewise (0.89 against 0.66 to 0.71; P2 fails). The patch does what it was built for (swap harm falls in
   361 of 496 cells, P3). At a quarter strength it costs 0.051.
5. **The turn carries a reader's direction between steps on scenarios it was not fitted on, in part.** From step 4
   the plain copy keeps a median 0.08 of the choice and the turned copy 0.23; from step 10, 0.46 and 0.52
   (T1, T2). A rotation fitted on shuffled pairs keeps nothing.
6. **The mirror gives the other answer with no donor** for 89 of 89 pairs, and reaches half the opposite
   choice for 61 (M1); it falls short of what a linear read predicts for 69 (M2). The path from step 12 to the two
   bytes is not linear, and shares above 1 go with that (N1).

The CIRISHolon session's three stated expectations: the excess explains the shares above 1 (**seen**, N1); the
harmful folds are few oblique cells (**oblique, not few**: F1 and F2 hold, F3 fails); the sparse patch is cheaper than
its random turns and the exact one is not (**half**: P1 holds, P2 fails).

## Gates and the run

- G-ZERO: largest logit change under the zero patch 0.0.
- G-ALGEBRA: relative error 9.6e-15.
- G-RANDOM: a plain random span dropped leaves a median 0.990.
- G-SEEN: own direction erased leaves a median 0.179.
- G-TEXT (`fold2_text_gate.json`, run before the model read the text): 535 of 536 pairs of scenarios labelled held or
  independent in both texts carry the same label (bar 90% on 100 or more). On the staked text alone the rule gives
  371 held, 295 independent, 154 undeclared; the lines use the labels frozen before it was read.
- All gates hold. 89 of 178 pairs entered (31 of 41 scenarios); the other 89 had a FIT contrast under 2.0. Total rank
  of the scenario spans 70; smallest eigenvalue of their Gram matrix 0.026. 200 positions per form;
  1000 plain windows for the prices. One run, 3 processes, 2,963 s.

## Lines

| line | branch | odds stated | staked text | exploring run |
|---|---|---|---|---|
| S1 | **holds** | 0.95 | 89 pairs enter (bar 60) | holds |
| N1 | **holds** | 0.80 | correlation of kept-alone with the excess 0.86 (bar 0.5); excess ≥ 0.1 for 51 of 89 (bar a third) | holds |
| M1 | **holds** | 0.70 | mirror below zero for 89 of 89 (bar nine in ten); at or under −0.5 for 61 (bar half); median −0.64 | holds |
| M2 | **holds** | 0.70 | mirror above the linear mirror for 69 of 89 (bar six in ten); median gap 0.24 | holds |
| K1 | **holds** | 0.65 | held scenarios add for 55 of 89 (bar half); medians 0.91 and 0.96 | holds |
| D1 | **holds** | 0.70 | median left 0.880 against 0.868 for the controls (bar: no more than 0.05 under); under every control for 9 of 79 (bar a quarter or fewer) | holds |
| D2 | **fails** | 0.65 | median left 0.411 against 0.481 (bar: 0.05 or more under, met); under every control for 25 of 89 (bar a third or more, **not met**) | holds |
| D3 | **holds** | 0.70 | fold's cost ≥ 0.1 for 42 of 79 (bar a third); median 0.120 | holds |
| X1 | **fails** | 0.15 | median net harm 0.0247 in held cells against 0.0244 in independent cells, a ratio of 1.01 (bar 1.5) | fails |
| X2 | **fails** | 0.45 | Spearman of a removal's loss with phi over held cells 0.029 (bar 0.1) | holds |
| F1 | **holds** | 0.75 | Spearman of net harm with obliqueness over independent cells 0.21 (bar 0.1) | holds |
| F2 | **holds** | 0.50 | cells overlapping above chance (209 of 496) carry 0.57 of the positive net harm (bar 0.5) | holds |
| F3 | **fails** | 0.05 | net harm ≥ 0.05 nats in 141 of 496 independent cells, 28% (bar a tenth or fewer) | fails |
| P1 | **holds** | 0.90 | exact patch 0.896 nats per byte; its random turns 0.65 to 0.76 | holds |
| P2 | **fails** | 0.08 | sparse patch (36 blocks) 0.891; its random turns 0.66 to 0.71 | fails |
| P3 | **holds** | 0.70 | swap harm lower under the exact patch in 361 of 496 independent cells (bar half); median harm 0.031 to 0.010 | holds |
| T1 | **holds** | 0.70 | turned above plain for 72, 69, 61, 62 of 89 from steps 4, 6, 8, 10 (bar two thirds, 60); shuffled medians all under 0.01 | holds |
| T2 | **holds** | 0.85 | turned keeps half or more for 5, 7, 16 of 89 from steps 4, 6, 8 (bar fewer than a third); from step 10, 46 | holds |

Brier score of the stated odds over the 18 lines: 0.095. One line went against its stated odds: D2 (0.65), which
met its median bar and missed its count bar. X2 held on the exploring run, on its bar, and does not repeat.

## The reader alone

Kept alone, a pair's direction carries a median 0.92 of the choice (half or more for 86 of 89); erased,
0.18 is left. The excess a = kept + erased − 1 has median 0.13 and 90th percentile 0.31. Pairs kept above
1.2: he/it, he/she, her/him, her/his, him/me, said/says, their/your, will/would; 5 of these 8 are among the 8 largest a.

## Drops

Share of the choice left, medians over pairs. "Control" is ten spans of the same rank drawn through the spread.

| dropped | pairs | rank | whole | control | under every control | added loss | control | protected | control | fold's cost | cost ≥ 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| independent | 79 | 10 | 0.880 | 0.868 | 9 | 0.014 | 0.010 | 0.991 | 0.994 | 0.120 | 42 |
| held | 89 | 47 | 0.411 | 0.481 | 25 | 0.148 | 0.095 | 0.945 | 0.958 | 0.498 | 83 |
| undeclared | 89 | 10 | 0.817 | 0.869 | 17 | 0.029 | 0.015 | 0.978 | 0.985 | 0.142 | 54 |

A joint the stories did not declare (share under 0.8 with the independent scenarios dropped, protected):
in/on.

## Cells

One cell is a reader and one other scenario. Harm in nats between the reader's two bytes.

| joint | cells | loud by removal | swap harm | control | above control | net harm | net ≥ 0.05 | overlap above chance | their share of harm | net harm with obliqueness | removal loss with phi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| independent | 496 | 29 (5.8%) | 0.031 | 0.006 | 399 | 0.024 | 141 | 209 | 0.57 | 0.21 | 0.07 |
| held | 1618 | 162 (10.0%) | 0.031 | 0.005 | 1318 | 0.025 | 478 | 1020 | 0.71 | 0.23 | 0.03 |
| undeclared | 556 | 46 (8.3%) | 0.032 | 0.007 | 432 | 0.023 | 137 | 266 | 0.60 | 0.27 | -0.03 |

Net harm, median, in cells whose spans overlap above chance against the rest: independent 0.034 against
0.018; held 0.030 against 0.017.

The twelve independent cells with the largest net harm (reader ← scenario swapped; net harm; largest cosine between
the two spans):

| cell | net harm | cosine |
|---|---|---|
| they/we <- there_who | 0.71 | 0.29 |
| friend/things <- there_who | 0.57 | 0.17 |
| best/two <- there_who | 0.56 | 0.45 |
| friend/things <- big_little_small_and_2 | 0.53 | 0.22 |
| she/they <- there_who | 0.44 | 0.29 |
| he/they <- there_who | 0.43 | 0.29 |
| this/what <- there_who | 0.42 | 0.12 |
| until/when <- there_who | 0.37 | 0.23 |
| into/to <- big_little_small_and_2 | 0.34 | 0.33 |
| from/into <- there_who | 0.34 | 0.39 |
| lived/was <- decided_loved_ran_and_4 | 0.33 | 0.78 |
| always/very <- there_who | 0.30 | 0.29 |

Nine of the twelve are swaps of the one scenario `there_who`.

Largest cosine between two scenarios' spans, median (and the number above chance): held 0.28 (136 of 251);
independent 0.20 (36 of 106); undeclared 0.21 (45 of 108).

## Patches

Added next-byte loss in nats per byte with the patch at every position (95% interval); the loss with no patch is
0.770. "Own left" is the median share of a reader's choice left under the patch.

| patch | strength | price | own left | own left ≥ 0.8 (of 89) |
|---|---|---|---|---|
| exact | 0.25 | 0.051 (0.049 to 0.053) | 0.90 | 84 |
| exact | 0.5 | 0.237 (0.233 to 0.240) | 0.73 | 24 |
| exact | 1.0 | 0.896 (0.889 to 0.903) | 0.44 | 1 |
| sparse | 0.25 | 0.048 (0.046 to 0.050) | 0.92 | 86 |
| sparse | 0.5 | 0.226 (0.223 to 0.230) | 0.75 | 31 |
| sparse | 1.0 | 0.891 (0.884 to 0.898) | 0.47 | 2 |
| first-order | 1.0 | 0.894 (0.879 to 0.911) | 0.28 | 11 |

Random turns at full strength: exact 0.65 to 0.76; sparse 0.66 to 0.71; first-order 0.10 to 0.11. Largest singular
value: exact 15.9, sparse 15.1, first-order 5.8.

Swap harm in independent cells, median: 0.031 with no patch, 0.010 under the exact patch (lower in
361 of 496), 0.016 under the sparse (lower in 331). In the cells that overlap above chance:
0.046, 0.013, 0.017.

Not staked, and noted: the full-strength prices are about 1.7 times the exploring run's (0.52 and 0.45 there). The
spans here have total rank 70 against 63 and the exact map a largest singular value of 15.9 against 11.8, with 8
more pairs entered. The price of the patch moves with which pairs enter; the order (patch dearer than its turns)
did not.

## The turn

Share of the choice kept when a pair's direction from an earlier step is kept alone at step 12; the rotation is
fitted on the other half of the scenarios. Medians over 89 pairs.

| from step | plain | turned | shuffled fit | turned above plain | turned ≥ 0.5 | plain ≥ 0.5 | cosine to step 12, plain | turned |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.08 | 0.23 | 0.00 | 72 | 5 | 0 | 0.40 | 0.58 |
| 6 | 0.12 | 0.26 | 0.01 | 69 | 7 | 1 | 0.46 | 0.63 |
| 8 | 0.22 | 0.33 | 0.01 | 61 | 16 | 5 | 0.61 | 0.74 |
| 10 | 0.46 | 0.52 | 0.00 | 62 | 46 | 33 | 0.82 | 0.88 |

## What this does and does not say

- "Fit for purpose", as staked, asked whether a reader can drop what the stories decide apart from it. It can, at the
  cost of dropping that much of any state: the scenarios the stories decide apart are not a worse thing to lose than
  a same-size span. What the stories say is together or apart does not order the harm of the swap as staked; the angle
  between spans does.
- A linear map after step 12 that sets the overlaps to zero is not a repair. It lowers the harm of a swap and more
  than doubles the loss. Whether a patch trained against the loss, or one put in earlier, does better is open.
- **The swap's donors** (pointed out by the CIRISHolon session after scoring; the definition is the frozen one). The
  donor state is taken at a place where one of the other scenario's words is the answer. At the reader's place that
  scenario is not being answered. So the swap writes "one of your words comes next" into the reader's place, as well
  as the scenario's other value. Every scenario is loud at its own answer place, whatever the stories say about it
  and the reader, and that alone would give harm in most cells, harm above the matched span, and no ordering by the
  stories' joints. X1, F1, F2, F3 and P3 measure what the presence of another place's answer costs a reader. They do
  not separate that from what its value costs. The corrected swap takes donors at places of the reader's own kind,
  from the windows where the other scenario's value differs. It was staked and scored as FOLD-2b
  (`FOLD2B_RESULTS.md`): the swap here measured presence (a median 0.035 nats, against 0.0010 for the value alone in
  the same span).
- The lines that use no donor (D1, D2, D3, X2, K1) are not touched by this. By removal the stories' joints show at the
  median and not in the dose: dropping the held scenarios leaves 0.41 against 0.48 for matched spans and dropping the
  independent ones 0.88 against 0.87; a removal is loud in 10.0% of held cells and 5.8% of independent cells.
- Net harm's level is not a finding (the swap puts more into the state than its control does); the comparisons
  between kinds of cell and against obliqueness are.
- One model, one step, the last position. Owed: the run with whatever divides by the state's size after step 12 held
  at the unpatched value (the engine has no such intervention); the same reads where the choice waits; a second
  model.
