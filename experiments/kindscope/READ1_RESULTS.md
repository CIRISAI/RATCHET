# READ-1 — results

Scored 2026-12-07 from `read1_result.json` (sha256 `99ff23be…13f2022`), under `PREREG_READ1.md` with its Amendment 1.
Every number here is **measured**, on one model (GoldWorm v6 base, 2.76 million parameters) and on 600 positions per
word pair from text the model was not trained on. Processor only.

## In short

1. **One direction is needed and is enough, when the rest of the state is set to its average.** For all 13 word pairs
   that entered, the direction a reader uses to tell the two words apart, kept alone at the pair's step, carries
   between 0.63 and 1.57 of the contrast (at least 0.90 for 12 of the 13), above every one of 200 control directions at
   every dose. Taken away at the same step, between 0.03 and 0.51 is left. No pair is a "shadow" by the staked test.
2. **It is not enough when the rest is set to zero.** With the read taken about the origin, as first written, no pair
   passes: the share kept runs from −0.63 to 0.86 and is negative for 5 of 13. What "drop the rest" means decides the
   answer.
3. **Rank 1 is enough for 12 of 13** (about the average). `in / on` needs 16.
4. **A rotation between steps adds nothing to a plain copy on the staked measure**, and the staked measure was badly
   chosen (below). Read afterwards on the four last steps only, where the answer's position holds the choice, a fitted
   rotation carries a state forward better than a plain copy; that reading is not staked.

Of the ten lines, two hold (K1, T3) and eight do not. Both forms of P3 and of P4, and P2, which came from the
CIRISHolon session, do not hold; P3 about the origin meets its own "counts against" condition.

## Gates and the run

- dose 1 leaves the answer as it was (worst, logits): 1.1e-05
- a replay with nothing set gives the answer (worst, logits): 8.6e-06
- pass: True

Contrasts entered: 13 of 16. Not entered: {'happy sad': 1.2875661849975586, 'big little': 1.9573040008544922, 'girl boy': 1.893697738647461}

- `wasm/tests/gate_read.py`: 8 of 8 gates pass on the build used.
- 13 of 16 pairs entered. Not entered (FIT contrast under 2.0): happy/sad 1.29, big/little 1.96, girl/boy 1.89.
- The run was started twice. The first, on 8 processes, was stopped by this session after 6 pairs because of the heat
  it put on a shared machine, before any of its numbers was read. The second, on 3 processes, ran to the end. The 6
  pairs the first run finished agree with the second in all 46,980 numbers, to 1.6 × 10⁻¹⁴ (bootstrap intervals
  left out: they draw from a stream that the order of work moves).
- Check stated in Amendment 1: a same-site swap after a look-back step and after the rewrite step that follows it
  agree exactly (the "same-site" rows below come in equal pairs).

## The lines

| line | odds given | outcome | what was measured |
|---|---|---|---|
| P3-C | 0.25 | **does not hold** | 13 things, 0 shadows. It needed one of each. |
| P3-L | 0.20 (against: 0.45) | **does not hold; counts against** | 0 things, 3 shadows (is/was, will/would, and/but). |
| P4-C | 0.20 | **does not hold** | All 13 pairs are carried at 2 or more writes, and 12 of them saturate at rank 1. |
| P4-L | 0.35 | **does not hold** | r_sat runs from 1 (said/asked) to above 32; one pair at rank 1 is enough to fail it. |
| P2 | 0.35 | **does not hold** | Median Spearman 0.14 over the 3 pairs with a site early enough; positive in 2 of 3. Thin. |
| T1 | 0.90 | **does not hold** | The turn beats every control in 24% of the 132 pairs of steps. |
| T2 | 0.30 | **does not hold** | Median (turn − shift) = −0.04. |
| T3 | 0.30 | **holds** | Median (linear − turn) = 0.01. |
| K1 | 0.45 | **holds** | 13 of 13 keep at least half and more than every control. |
| K2 | 0.40 | **does not hold** | The writing direction keeps more than the reading direction in 3 of 13. |

## Each pair at its step, rank 1

Arm C is the read about the average state; arm L about the origin. "Removed" and "kept only" are shares of the
contrast that survive. Controls are 100 random and 100 shuffled-label directions.

| contrast | fit, score contrast | site | writes | arm | removed | kept only (dose 0) [95%] | controls median, max | writing dir. | test | r_sat |
|---|---|---|---|---|---|---|---|---|---|---|
| was were | 5.29, 5.51 | 9 (look back 5) | 3 | C | 0.51 | 1.03 [0.99, 1.07] | 0.47, 0.74 | 1.04 | thing | 1 |
| | | | | L | 0.51 | 0.51 [0.46, 0.58] | -0.01, 0.74 | -0.03 | neither | above 32 |
| is are | 6.38, 7.21 | 8 (rewrite 4) | 2 | C | 0.50 | 0.96 [0.93, 0.98] | 0.39, 0.77 | 0.89 | thing | 1 |
| | | | | L | 0.43 | 0.59 [0.54, 0.65] | 0.07, 0.63 | 0.20 | neither | 16 |
| has have | 12.86, 12.83 | 11 (look back 6) | 2 | C | 0.08 | 1.15 [1.12, 1.17] | 0.02, 0.89 | 1.11 | thing | 1 |
| | | | | L | 0.08 | 0.26 [0.26, 0.27] | 0.01, 0.62 | 1.17 | neither | 2 |
| he she | 3.85, 4.02 | 11 (look back 6) | 2 | C | 0.06 | 1.57 [1.51, 1.64] | 0.01, 0.87 | 1.25 | thing | 1 |
| | | | | L | 0.06 | 0.37 [0.35, 0.38] | 0.01, 1.25 | 1.40 | neither | 4 |
| his her | 5.42, 5.76 | 11 (look back 6) | 2 | C | 0.03 | 1.30 [1.24, 1.35] | 0.01, 0.71 | 1.12 | thing | 1 |
| | | | | L | 0.03 | -0.63 [-0.68, -0.58] | -0.02, 0.96 | -0.02 | neither | above 32 |
| it they | 2.26, 2.23 | 11 (look back 6) | 2 | C | 0.13 | 0.98 [0.87, 1.08] | 0.01, 0.79 | 0.97 | thing | 1 |
| | | | | L | 0.13 | 0.19 [0.17, 0.22] | -0.01, 1.06 | 0.12 | neither | 2 |
| is was | 7.68, 7.42 | 11 (look back 6) | 2 | C | 0.26 | 0.99 [0.95, 1.04] | 0.01, 0.70 | 0.97 | thing | 1 |
| | | | | L | 0.26 | -0.45 [-0.49, -0.41] | -0.01, 0.49 | 0.86 | shadow | 16 |
| can could | 5.88, 5.90 | 11 (look back 6) | 2 | C | 0.04 | 1.15 [1.10, 1.20] | 0.01, 0.79 | 0.97 | thing | 1 |
| | | | | L | 0.04 | 0.77 [0.74, 0.81] | 0.01, 1.39 | 1.55 | neither | 2 |
| will would | 5.35, 5.87 | 11 (look back 6) | 2 | C | 0.09 | 1.30 [1.24, 1.35] | 0.01, 0.93 | 1.13 | thing | 1 |
| | | | | L | 0.08 | -0.55 [-0.58, -0.52] | -0.01, 0.80 | 0.22 | shadow | 32 |
| this that | 4.95, 5.35 | 10 (rewrite 5) | 4 | C | 0.51 | 0.93 [0.90, 0.97] | 0.37, 0.74 | 0.95 | thing | 1 |
| | | | | L | 0.55 | -0.23 [-0.32, -0.14] | 0.05, 0.59 | 0.53 | neither | 32 |
| and but | 4.49, 5.26 | 7 (look back 4) | 2 | C | 0.47 | 0.95 [0.91, 0.98] | 0.42, 0.89 | 0.65 | thing | 1 |
| | | | | L | 0.30 | -0.01 [-0.08, 0.06] | 0.02, 0.91 | -0.00 | shadow | above 32 |
| in on | 2.60, 2.71 | 10 (rewrite 5) | 5 | C | 0.43 | 0.63 [0.56, 0.71] | 0.07, 0.29 | 0.54 | thing | 16 |
| | | | | L | 0.51 | 0.45 [0.31, 0.61] | 0.01, 0.55 | 0.70 | neither | 32 |
| said asked | 2.25, 1.98 | 12 (rewrite 6) | 5 | C | 0.18 | 0.91 [0.72, 1.10] | 0.01, 0.42 | 1.02 | thing | 1 |
| | | | | L | 0.24 | 0.86 [0.52, 1.25] | 0.02, 1.46 | 11.26 | neither | 1 |

Two things qualify the first finding.

- **Eight of the 13 pairs have their step at look back 6 or rewrite 6**, with at most one rewrite step left before the
  answer. There the test is clean (removal leaves 0.03 to 0.26, a random direction kept alone carries about nothing)
  and shallow: little is computed after it. The five with an earlier step (and/but, is/are, was/were, this/that,
  in/on) keep 0.63 to 1.03 and lose about half under removal (0.43 to 0.51 left); there a random direction kept
  alone still carries 0.07 to 0.47, because later look-back steps fetch the choice again from earlier letters.
- **The shuffled-label controls come close**: the best of 100 keeps 0.29 to 0.93, where the best random direction keeps
  0.04 to 0.50 (`read1_posthoc.json`). At these steps the direction between the two words is the main way these
  sentences differ, so a direction fitted to wrong labels sometimes lands near it. The own direction still beats all
  200 at every dose.

A share above 1 (he/she 1.57) says the rest of the state, on average, works against the choice.

## The dose curve, arm C, rank 1

| contrast | 0.75 | 0.5 | 0.25 | 0.1 | 0 |
|---|---|---|---|---|---|
| was were | 1.04 / 0.93 / 0.98 | 1.05 / 0.81 / 0.93 | 1.05 / 0.65 / 0.84 | 1.04 / 0.55 / 0.78 | 1.03 / 0.47 / 0.74 |
| is are | 1.02 / 0.93 / 0.99 | 1.02 / 0.81 / 0.94 | 1.00 / 0.63 / 0.87 | 0.97 / 0.49 / 0.81 | 0.96 / 0.39 / 0.77 |
| has have | 1.07 / 0.90 / 1.03 | 1.12 / 0.70 / 1.02 | 1.15 / 0.40 / 0.97 | 1.15 / 0.18 / 0.92 | 1.15 / 0.02 / 0.89 |
| he she | 1.19 / 0.97 / 1.08 | 1.38 / 0.81 / 1.11 | 1.52 / 0.48 / 1.04 | 1.57 / 0.21 / 0.95 | 1.57 / 0.01 / 0.87 |
| his her | 1.12 / 0.90 / 1.01 | 1.22 / 0.70 / 0.98 | 1.28 / 0.39 / 0.88 | 1.30 / 0.17 / 0.78 | 1.30 / 0.01 / 0.71 |
| it they | 1.08 / 0.86 / 1.06 | 1.09 / 0.60 / 1.03 | 1.04 / 0.28 / 0.92 | 1.00 / 0.11 / 0.84 | 0.98 / 0.01 / 0.79 |
| is was | 1.08 / 0.94 / 1.03 | 1.09 / 0.73 / 0.98 | 1.04 / 0.39 / 0.85 | 1.01 / 0.17 / 0.76 | 0.99 / 0.01 / 0.70 |
| can could | 1.08 / 0.90 / 1.02 | 1.13 / 0.70 / 0.98 | 1.16 / 0.39 / 0.90 | 1.16 / 0.17 / 0.84 | 1.15 / 0.01 / 0.79 |
| will would | 1.13 / 0.95 / 1.07 | 1.24 / 0.78 / 1.10 | 1.30 / 0.45 / 1.05 | 1.31 / 0.19 / 0.99 | 1.30 / 0.01 / 0.93 |
| this that | 1.01 / 0.91 / 0.97 | 1.00 / 0.77 / 0.91 | 0.97 / 0.58 / 0.82 | 0.95 / 0.45 / 0.77 | 0.93 / 0.37 / 0.74 |
| and but | 1.01 / 0.97 / 1.01 | 1.01 / 0.89 / 1.00 | 0.98 / 0.71 / 0.96 | 0.96 / 0.54 / 0.91 | 0.95 / 0.42 / 0.89 |
| in on | 0.99 / 0.90 / 0.95 | 0.92 / 0.66 / 0.82 | 0.80 / 0.32 / 0.59 | 0.71 / 0.16 / 0.41 | 0.63 / 0.07 / 0.29 |
| said asked | 1.00 / 0.79 / 0.89 | 0.98 / 0.55 / 0.75 | 0.95 / 0.28 / 0.59 | 0.92 / 0.11 / 0.49 | 0.91 / 0.01 / 0.42 |

## The hard read by rank

Arm C (own; best of 16 controls of the same rank):

| contrast | 1 | 2 | 4 | 8 | 16 | 32 | rises |
|---|---|---|---|---|---|---|---|
| was were | 1.03; 0.74 | 1.05; 0.69 | 1.02; 0.94 | 1.03; 1.01 | 1.02; 1.02 | 1.01; 1.01 | yes |
| is are | 0.96; 0.77 | 0.95; 0.83 | 0.97; 0.88 | 0.97; 0.90 | 1.01; 1.00 | 1.00; 1.00 | yes |
| has have | 1.15; 0.89 | 1.17; 0.91 | 1.13; 1.02 | 1.10; 1.06 | 1.06; 1.07 | 1.04; 1.04 | yes |
| he she | 1.57; 0.87 | 1.48; 1.37 | 1.38; 1.34 | 1.25; 1.25 | 1.14; 1.14 | 1.07; 1.06 | no |
| his her | 1.30; 0.71 | 1.28; 1.27 | 1.22; 1.23 | 1.14; 1.14 | 1.10; 1.10 | 1.06; 1.07 | no |
| it they | 0.98; 0.79 | 0.91; 0.78 | 0.96; 0.79 | 1.03; 0.93 | 1.01; 0.98 | 1.03; 1.07 | no |
| is was | 0.99; 0.70 | 1.11; 0.64 | 1.15; 0.78 | 1.09; 1.03 | 1.07; 1.07 | 1.04; 1.04 | no |
| can could | 1.15; 0.79 | 1.18; 1.06 | 1.16; 1.15 | 1.14; 1.11 | 1.08; 1.10 | 1.05; 1.05 | no |
| will would | 1.30; 0.93 | 1.33; 1.21 | 1.25; 1.17 | 1.19; 1.14 | 1.10; 1.09 | 1.06; 1.05 | no |
| this that | 0.93; 0.74 | 0.94; 0.82 | 0.93; 0.86 | 0.99; 0.97 | 1.01; 1.00 | 1.02; 1.02 | yes |
| and but | 0.95; 0.89 | 0.95; 0.96 | 0.99; 0.98 | 0.99; 1.00 | 1.00; 1.00 | 0.99; 1.01 | yes |
| in on | 0.63; 0.29 | 0.62; 0.25 | 0.80; 0.65 | 0.79; 0.73 | 0.85; 0.84 | 0.88; 0.91 | yes |
| said asked | 0.91; 0.42 | 1.11; 0.07 | 1.05; 0.14 | 1.03; 0.74 | 1.02; 1.00 | 0.97; 0.96 | no |

By rank 16 a control span of the same size keeps as much as the own span.

Arm L:

| contrast | 1 | 2 | 4 | 8 | 16 | 32 | rises |
|---|---|---|---|---|---|---|---|
| was were | 0.51; 0.74 | -0.08; 0.43 | -0.34; 0.55 | 0.17; 0.61 | -0.04; 0.88 | 0.45; 0.64 | no |
| is are | 0.59; 0.63 | 0.69; 0.65 | 0.80; 0.70 | 0.79; 0.83 | 0.99; 1.02 | 1.04; 1.05 | yes |
| has have | 0.26; 0.62 | 0.87; 0.24 | 0.78; 0.57 | 0.86; 0.80 | 0.89; 0.89 | 1.11; 1.05 | no |
| he she | 0.37; 1.25 | 0.41; 0.72 | 0.99; 0.83 | 0.65; 0.92 | 0.81; 0.96 | 0.90; 0.93 | no |
| his her | -0.63; 0.96 | -0.45; 0.25 | 0.18; 0.67 | 0.74; 0.98 | 0.71; 1.07 | 0.75; 1.06 | yes |
| it they | 0.19; 1.06 | 1.02; 0.86 | 1.06; 0.91 | 1.06; 1.70 | 1.12; 1.42 | 1.17; 1.20 | yes |
| is was | -0.45; 0.49 | -0.16; 0.29 | 0.47; 0.36 | 0.55; 0.71 | 0.87; 0.88 | 0.99; 1.05 | yes |
| can could | 0.77; 1.39 | 1.39; 0.96 | 1.20; 1.35 | 0.91; 1.09 | 0.86; 1.20 | 0.99; 1.01 | no |
| will would | -0.55; 0.80 | -0.01; 0.54 | 0.12; 0.38 | -0.02; 0.86 | 0.66; 0.88 | 0.91; 1.17 | no |
| this that | -0.23; 0.59 | -0.17; 0.37 | 0.38; 0.66 | 0.52; 0.70 | 0.80; 0.95 | 0.85; 1.01 | yes |
| and but | -0.01; 0.91 | 0.04; 0.59 | 0.01; 0.58 | 0.06; 0.41 | 0.41; 0.50 | 0.46; 0.64 | yes |
| in on | 0.45; 0.55 | 0.43; 0.39 | 0.49; 0.44 | 0.45; 0.52 | 0.74; 0.84 | 0.83; 1.00 | yes |
| said asked | 0.86; 1.46 | 2.12; 0.48 | 1.65; 0.21 | 1.53; 0.98 | 1.13; 1.14 | 1.06; 1.04 | no |

## By step (not staked): where the direction comes to matter

Median over the 13 pairs, arm C, rank 1, on 200 positions per pair. Steps are numbered 2 to 13 (step 1 is the letter
table).

| step | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kept alone | 1.01 | 1.02 | 1.02 | 1.01 | 1.00 | 1.00 | 0.97 | 1.00 | 1.03 | 1.06 | 1.12 | 1.08 |
| best of 16 controls, kept alone | 1.00 | 1.01 | 0.99 | 0.99 | 0.98 | 0.96 | 0.92 | 0.87 | 0.94 | 0.79 | 0.50 | 0.45 |
| taken away | 0.98 | 0.98 | 0.97 | 0.97 | 0.95 | 0.94 | 0.83 | 0.83 | 0.66 | 0.63 | 0.14 | 0.04 |

In the first six steps anything can be dropped at the answer's position and the choice survives: it is not there yet.
It arrives through the last three look-back steps, as the page's trace shows for single sentences.

## The turn between steps

Staked measure: share of the gap moved, median over pairs of words.

| from a to b | pairs | identity | shift | turn | linear | best random turn | best shuffled turn |
|---|---|---|---|---|---|---|---|
| later by 1 | 11 | 0.32 | 0.29 | 0.31 | 0.30 | 0.44 | 0.48 |
| later by 2 to 4 | 27 | 0.36 | 0.30 | 0.34 | 0.30 | 0.47 | 0.47 |
| later by 5 or more | 28 | 0.51 | 0.41 | 0.46 | 0.51 | 0.50 | 0.51 |
| earlier by 1 | 11 | 0.26 | 0.25 | 0.21 | 0.20 | 0.41 | 0.46 |
| earlier by 2 to 4 | 27 | 0.32 | 0.33 | 0.18 | 0.20 | 0.40 | 0.43 |
| earlier by 5 or more | 28 | 0.48 | 0.52 | 0.07 | 0.09 | 0.36 | 0.36 |

Same-site swap (the ceiling), by site: 1: 0.07, 2: 0.07, 3: 0.11, 4: 0.11, 5: 0.19, 6: 0.19, 7: 0.33, 8: 0.33, 9: 0.64, 10: 0.64, 11: 1.00, 12: 1.00

**The staked measure is defective, and the defect is this session's.** A replacement that only erases the
recipient's own answer moves it to the middle, which this measure scores as about one half. That is why random
rotations score 0.36 to 0.50 and often "beat" the turn. Two further faults in the design: most pairs of steps have no
key to move (a same-site swap moves 0.07 to 0.33 at steps before look back 5), and the best of 20 controls is a
maximum set against a single value. T1, T2 and T3 stand as scored above. They say little.

**Read afterwards, not staked** (`read1_posthoc.py`, `read1_posthoc.json`): the share of swaps in which the
recipient gives the donor's answer, among swaps whose two answers differ, for the 12 ordered pairs among the last four
steps (the others are in the file). Chance is about 0.5.

| | plain copy | re-centred | one rotation | linear map | random rotations (median) |
|---|---|---|---|---|---|
| look back 5 → rewrite 5 | 0.61 | 0.58 | 0.61 | 0.58 | 0.47 |
| look back 5 → look back 6 | 0.72 | 0.70 | 0.84 | 0.91 | 0.49 |
| look back 5 → rewrite 6 | 0.59 | 0.51 | 0.78 | 0.83 | 0.49 |
| rewrite 5 → look back 6 | 0.83 | 0.83 | 0.90 | 0.92 | 0.49 |
| rewrite 5 → rewrite 6 | 0.66 | 0.63 | 0.79 | 0.86 | 0.49 |
| look back 6 → rewrite 6 | 0.75 | 0.73 | 0.88 | 0.92 | 0.49 |
| rewrite 6 → look back 5 | 0.88 | 0.86 | 0.73 | 0.66 | 0.46 |
| rewrite 6 → rewrite 5 | 0.91 | 0.89 | 0.71 | 0.65 | 0.46 |
| rewrite 6 → look back 6 | 0.97 | 0.95 | 0.97 | 0.98 | 0.50 |
| look back 6 → look back 5 | 0.87 | 0.88 | 0.79 | 0.69 | 0.46 |
| look back 6 → rewrite 5 | 0.88 | 0.88 | 0.85 | 0.67 | 0.48 |
| rewrite 5 → look back 5 | 0.70 | 0.69 | 0.70 | 0.67 | 0.47 |

Carried forward (the first six rows), the rotation beats the plain copy in 5 and ties in 1, and a free linear
map beats the rotation in 5. Carried backward (the last six), the plain copy beats the rotation in 4 and ties in
2. In all 12 pairs the rotation beats every one of its 20 controls. This is the direction of *Plato's Key* (a rotation helps, a trained map adds little), seen
inside one model, on 12 pairs of steps chosen after the staked lines were read. It is **open**, not measured as a
stake.

## Moving a direction (P2)

| contrast | site | pairs | Spearman(spread, mismatch) | median mismatch: identity, turn, linear | lowest-spread quarter |
|---|---|---|---|---|---|
| was were | 9 | 6 | 0.14 | 0.21, 0.24, 0.21 | 0.04 |
| is are | 8 | 10 | 0.54 | 0.18, 0.11, 0.11 | 0.06 |
| and but | 7 | 15 | -0.02 | 0.14, 0.09, 0.10 | 0.02 |

Only three pairs of words had a step early enough to leave six or more pairs of steps. The line does not hold on
them. The design could not have tested it well: most kinds arrive at the answer's position too late.

## What this does and does not show

- **Measured:** on this model, at the answer's position, the reading direction is both needed and enough for 13 word
  choices, when "the rest" is set to its average. This is the first result here in which one statement carries both
  the removal and the read.
- **Not shown:** that a kind is one direction anywhere earlier. The choice sits at earlier letters for most of the
  model's depth, and this run read only the answer's position.
- **Not shown:** anything about two readers together (the reading and the writing direction). K2 compared them one
  at a time.
- **Owed:** the same read at the position where the choice waits (the subject's last letter); a transfer measure that
  separates installing the donor's answer from erasing the recipient's, staked; a second, independently trained
  model for the two-model form.
