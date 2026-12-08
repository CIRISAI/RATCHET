# FOLD-2b — results

Scored 2026-12-08 from `fold2b_result.json` (sha256 `751dc8721e2c4299585dac0969bada6554c50fd6611436e048d18e4b698a2d95`), made by
`fold2b_report.py` from `fold2b_raw.json` (sha256 `3bc784fe4394769ec762eb0ae0553e5ab5aecf36d69c280c974a29b10e2a8c67`), under
`PREREG_FOLD2B.md` as frozen at RATCHET `3886471e` (sha256 in `PREREG_FOLD2B.sha256`). No amendment. Every number is
**measured**, on one model (GoldWorm v6 base), after step 12 at the place where the answer is written, on 32 MB of
text no run or count had read before the freeze. Processor only.

This is FOLD-2's swap with its defect removed (`FOLD2_RESULTS.md`, the last section): the other scenario's value is
the last of its words in the 128 bytes the model is shown, and donors are states at the reader's own places.

## In short

13 of 15 lines hold (C1, C2, P1, P2, Q1, M1, T2, T3, T4, T1, F2, F3, S1); 2 do not (F1, O1).

1. **FOLD-2's swap measured presence.** Putting in another scenario's coordinates from its own answer place costs a
   median 0.035 nats; swapping only its value in the same span costs 0.0010, and the first is the larger in 1259 of
   1507 cells (P1). Taking the scenario's word out of the window costs almost nothing (P2).
2. **The value is in the state at the reader's place** in 1036 of 1507 cells (C1), and the scenario's answer span holds
   a median 0.67 of what can be read of it, against 0.41 for a drawn span of the same rank (C2).
3. **The reader does not use it through the answer span.** Where the text ties the two, a value swap in the answer
   span moves the model by a median 0.04 of what the text's own dependence predicts (Q1). Through a span fitted where
   the value is remembered it takes 0.18 (M1) and moves with the text in 344 of 478 cells (T2), against 0.58 of
   cells for a drawn span (T3).
4. **The harm follows what the window says.** In the fitted span the median value harm is 0.0050 nats where the
   window ties the two and 0.0012 where it decides them apart; it is above the bar in 25% and 14% of cells (T1).
5. **Not clean where the window says apart.** There the fitted span is above the bar in 37 of 273 cells and below its
   negative in 17; the drawn span in 19 and 9 (F1 fails, by 0.016 over its bar). The answer span is within its bar (F2).
6. **The story joints of FOLD-2 do order the corrected harm, by the staked measure, against my odds of 0.10** (S1):
   median 0.0046 against 0.0008. Both medians are near zero and their ratio is fragile: the means are 0.0129 and
   0.0092, the shares above the bar 22% and 9%, and on the exploring run the medians were 0.0033 and 0.0031.
   Obliqueness of the answer spans does not order it (O1 fails).

What this changes in FOLD-2: its lines X1, F1, F2, F3 and P3 measured what the presence of another answer costs. With
the value alone varied, the harm is an order of magnitude smaller, sits mostly outside the answer spans FOLD-2 drew,
and goes with what the text ties together.

## Gates and the run

- G-SAME: largest change 1.2e-05. G-PLANT: median AUC with shuffled labels 0.497.
  G-TEXT: 1268 of 1274 cells labelled on both halves of the text carry the same label. All hold.
- 84 of 178 pairs entered, 29 scenarios, 2352 cells; 1507 scored. Not scored: 194 with fewer than 40 receiving states; 651 with fewer than two values of the scenario at these places.
- Window joints of all cells: 781 held, 686 independent, 885 undeclared. Against the story joints:
  story-held cells are window-held in 645, window-independent in 241; story-independent cells are window-held in
  39, window-independent in 292.
- The bar (95th percentile of the absolute difference between two same-value donor sets): 0.0175 nats in Q_G,
  0.0272 in M. One run, 3 processes, 4,814 s.

## Lines

| line | branch | odds stated | staked text | exploring run |
|---|---|---|---|---|
| C1 | **holds** | 0.90 | carried in 1036 of 1507 scored cells (bar half) | holds |
| C2 | **holds** | 0.85 | AUC in Q_G above the drawn span's in 668 of 1036 (bar more than half); median share in Q_G 0.67 (bar 0.5; drawn 0.41) | holds |
| P1 | **holds** | 0.95 | presence harm above value harm in Q_G in 1259 of 1507 (bar two thirds); medians 0.035 and 0.0010 nats | holds |
| P2 | **holds** | 0.85 | absence harm above the bar in 145 of 1507 (bar a fifth or fewer) | holds |
| Q1 | **holds** | 0.85 | median slope in Q_G 0.040 (bar under 0.1) | holds |
| M1 | **holds** | 0.80 | median slope in M 0.181 (bar 0.1 and twice Q_G's) | holds |
| T2 | **holds** | 0.75 | in M with the text in 344 of 478 (bar two thirds) | holds |
| T3 | **holds** | 0.70 | 0.72 in M against 0.58 in the drawn span (bar 0.05 more) | holds |
| T4 | **holds** | 0.65 | in Q_G with the text in 328 of 478 (bar six in ten) | holds |
| T1 | **holds** | 0.70 | median 0.0050 against 0.0012 (bar twice); above the bar 25% against 14% (bar 1.5 times) | holds |
| F1 | **fails** | 0.50 | M above the bar in 37 of 273 window-independent cells, the drawn span in 19 (bar: no more than the drawn share plus 0.05, which is 0.120; M is 0.136) | holds |
| F2 | **holds** | 0.35 | Q_G above the bar in 28 of 273, the drawn span in 19 (0.103 against a bar of 0.120) | fails |
| F3 | **holds** | 0.80 | drawn span above the bar in 46 and below its negative in 45 of 1036 | holds |
| S1 | **holds** | 0.10 | median value harm in M 0.0046 in story-held cells against 0.0008 in story-independent cells (bar 1.5 times) | fails |
| O1 | **fails** | 0.15 | Spearman of value harm in Q_G with obliqueness 0.067 (bar 0.1) | fails |

Brier score of the stated odds over the 15 lines: 0.135. Against the odds: S1 (0.10, holds) and F2 (0.35,
holds). F1 was at 0.50 and fails.

## Readability

Median AUC over the 1036 carried cells: whole state 0.71; inside Q_G 0.64; inside M 0.71; inside the drawn span
0.58; shuffled labels 0.50; along the reader's own direction 0.50. Q_G holds half or more of the
readable separation in 643 cells. Median largest cosine of M with Q_G 0.32, with the reader's own direction
0.28, with the reader's own scenario's span 0.45.

## Value harm, carried cells

Nats between the reader's two bytes. "Above" and "below" count cells past the bar and past its negative.

By the window joint:

| span | window joint | cells | median | mean | above | below |
|---|---|---|---|---|---|---|
| Q_G | held | 478 | 0.0014 | 0.0054 | 62 | 29 |
| Q_G | independent | 273 | 0.0007 | -0.0001 | 28 | 24 |
| Q_G | undeclared | 285 | 0.0008 | 0.0013 | 28 | 19 |
| M | held | 478 | 0.0050 | 0.0180 | 118 | 31 |
| M | independent | 273 | 0.0012 | 0.0065 | 37 | 17 |
| M | undeclared | 285 | 0.0029 | 0.0032 | 41 | 34 |
| drawn | held | 478 | 0.0004 | 0.0004 | 13 | 20 |
| drawn | independent | 273 | 0.0010 | 0.0019 | 19 | 9 |
| drawn | undeclared | 285 | 0.0005 | 0.0000 | 14 | 16 |

By the story joint of FOLD-2:

| span | story joint | cells | median | mean | above | below |
|---|---|---|---|---|---|---|
| Q_G | held | 694 | 0.0016 | 0.0043 | 95 | 45 |
| Q_G | independent | 166 | -0.0002 | 0.0000 | 12 | 12 |
| Q_G | undeclared | 176 | 0.0001 | -0.0002 | 11 | 15 |
| M | held | 694 | 0.0046 | 0.0129 | 155 | 54 |
| M | independent | 166 | 0.0008 | 0.0092 | 15 | 10 |
| M | undeclared | 176 | 0.0005 | 0.0047 | 26 | 18 |
| drawn | held | 694 | 0.0007 | 0.0008 | 32 | 25 |
| drawn | independent | 166 | 0.0004 | 0.0017 | 8 | 5 |
| drawn | undeclared | 176 | -0.0001 | -0.0007 | 6 | 15 |

Spearman of value harm with the window's V: Q_G 0.09, M 0.14, drawn -0.00. M's value harm is above Q_G's in
575 of 1036 cells. Slope of 0.25 or more, of 478 window-held cells: Q_G 57, M 207, drawn 11.

The twelve cells with the largest value harm in M (reader ← scenario; nats; window joint; V; slope):

| cell | value harm | window | V | slope |
|---|---|---|---|---|
| best/two <- there_who | 0.62 | held | 0.29 | 2.54 |
| an/no <- as_because_but_and_2 | 0.54 | held | 0.18 | 1.92 |
| best/two <- are_were | 0.44 | held | 0.33 | 1.74 |
| garden/ground <- by_in_on_and_1 | 0.25 | held | 0.76 | 0.76 |
| around/down <- bird_cat_dog_and_1 | 0.24 | held | 0.28 | 2.58 |
| we/you <- as_because_but_and_2 | 0.23 | independent | 0.04 | -7.61 |
| best/two <- big_little_small_and_2 | 0.22 | held | 0.31 | 2.62 |
| around/at <- is_lived_was | 0.22 | held | 0.21 | 0.95 |
| she/they <- is_lived_was | 0.21 | held | 0.18 | 0.75 |
| said/say <- are_were | 0.21 | held | 0.34 | 0.82 |
| around/up <- garden_ground_park_and_2 | 0.21 | held | 0.28 | 1.66 |
| many/no <- said_say_says | 0.18 | undeclared | 0.13 | 1.88 |

## Presence and absence

Presence harm (FOLD-2's swap), median by story joint: held 0.037, independent 0.033, undeclared 0.031; by
window joint: 0.040, 0.028, 0.037. Above the Q_G bar in 994 of 1507. Absence harm: median 0.0001. A swap from a
same-value donor against no swap: median -0.0013 in Q_G, -0.0010 in M.

## What this does and does not say

- A reader at its answer place uses another scenario's value where the 128 bytes tie the two, and takes about a fifth
  of what the text would license, through directions that are mostly not that scenario's answer span. The answer
  spans of FOLD-2 are where a scenario is answered. They are not where its value is kept for others.
- "Fit for purpose" at this cut: where the window says apart, the answer span is clean within its bar and the fitted
  span is not quite. Other-value donors differ from the receiver in more than the scenario's value, and the drawn
  span is the guard for that; the excess over it is 18 cells of 273.
- The value is the last word of a scenario in the window. A value held in another form is not measured.
- One model, one step, the last position. No patch was run. Owed still: the scale after step 12 held fixed for
  FOLD-2's patch prices; the same reads at an earlier step; a second model.
