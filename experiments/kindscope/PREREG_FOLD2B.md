# FOLD-2b — the swap with what it varies put right: a value from the window (preregistration)

Frozen 2026-12-08, before any model run on, or count of, the text named under Data. Processor only.

misfits: KS-DIRECT-ONLY, M-PLANT-OBS, M-BAR-FROM-THE-READ, M-ONE-MODEL-DELTA

plants: the three gates under Gates must hold on the staked run, or the run is VOID.

## Why

FOLD-2 (`FOLD2_RESULTS.md`) swapped another scenario's coordinates in a reader's state for those of a donor, and the
donor was a state at a place where that scenario's own word is the answer. The CIRISHolon session pointed out after
scoring that this varies whether the scenario is being answered as well as which value it has. FOLD-2's lines X1, F1,
F2, F3 and P3 are read with that limit. This stake runs the swap with the value alone varied.

The model is shown 128 bytes. So the value of a scenario at a reader's place is taken from those bytes and not from
the story.

## Definitions

Model, engine, the pairs (`fold_pairs.json`, sha256 `fef0ef1b8f20b3767cc430490cbc1b9edb8527134af58192d724380167fc368d`), the
scenarios and their story joints (`fold_scenarios.json`, sha256
`4afef7d4965276571dc6905db8bfb171935715ea484d2c8348ffda39200d7a17`), a position, entry, a pair's direction and centre, a
scenario's answer span Q_G, the step (after step 12, the last position) and the loss between a reader's two bytes: as
`PREREG_FOLD2.md`. 400 positions per form per split.

- **The window value** of scenario G at a place where pair A is answered: the last of G's words (all the words of the
  scenario, as the text gives them) in the 128 bytes shown, before A's word; none if there is none. A word of G that
  is the value at 10 or more of the places a span is fitted on is a **level**.
- **The window joint** of (A, G), from the text alone: over the places of A's two words in FIT (up to 20,000 per
  word), the 2 × levels table of A's answer against G's window value, levels with 20 or more. V is Cramér's V, raw and
  with the bias taken off. **Held**: corrected V ≥ 0.15, raw V √n ≥ 5, n ≥ 300. **Independent**: n ≥ 300 and raw
  V + 2√(df/n) < 0.15. **Undeclared** otherwise. The same table gives, per level, the log-odds of A's first word.
- **A cell** is a reader A and another scenario G. A's FIT places are split in two by turn. Spans and reading
  directions are fitted on the first half; every donor comes from the second.
- **M**, the span fitted where the value is remembered: at A's places, each state taken about the average for its own
  answer word; the level means of G's window value, weighted by the root of their counts, about their weighted mean;
  the leading right singular vectors, one fewer than the levels and at most 3. No model output and no word of A enters
  the fit beyond the centring.
- **The drawn span**: one span of Q_G's rank drawn through the spread, per scenario.
- **Carried.** The direction between the means of G's two commonest levels (fitted half), read on A's SCORE places
  with one of those two values, gives an area under the curve (AUC). The value is **carried at A's place** when the
  AUC from the whole state is 0.6 or more. The same direction projected into Q_G, into M and into the drawn span gives
  three more AUCs; **the share in Q_G** is (AUC in Q_G − 0.5)/(AUC whole − 0.5). The plant: the same with the fitted
  half's labels shuffled. A cell not carried is counted and listed and is left out of the value lines.
- **The swap.** For a receiving SCORE state x of A whose window holds level l, in span S: x + S Sᵀ(y − x), y a donor.
  Donors are states at A's own places with the same answer word as x: 3 whose window holds another level (**other**),
  3 + 3 in two disjoint sets whose window holds l (**same 1**, **same 2**), 3 whose window holds no word of G
  (**none**). Spans: Q_G, M, the drawn span. A receiving state needs 6 same and 3 other donors; a cell needs 40
  receiving states to be scored.
- **Value harm** of a cell in a span: the added loss under other donors minus under same 1, each the mean over its 3
  donors, then over receiving states. **Its noise**: same 1 minus same 2. **The bar**: the 95th percentile, over
  scored cells of the staked run, of the absolute noise in that span (the drawn span uses Q_G's bar). No number is
  set by hand.
- **With the text.** For each other-donor swap: the text's move is the log-odds of the receiver's own answer word
  given the donor's level minus given the receiver's level; the model's move is the signed change of the logit
  difference toward the receiver's answer, against the mean under same 1. A cell with 30 or more such swaps has a
  **sign** (the mean of the model's move times the sign of the text's move is above zero: with the text) and a
  **slope** (sum of products over sum of squared text moves). A slope of 1 is the text's whole dependence.
- **Presence harm**: FOLD-2's swap in Q_G (a donor at G's own answer place, about the two centres), against no
  intervention. **Absence harm**: none donors minus same 1, in Q_G.

What the CIRISHolon session noted and this stake states: value harm is a difference of two swaps into the same
coordinates from states of the same kind, so most of what the scale after step 12 does cancels in it. Presence harm
does not have that property.

## What had been looked at when this was frozen

- FOLD-2 in full, on bytes 16,000,000 to 48,000,000 of the train file.
- A smoke run of `fold2b.py` on 30 pairs, and **a first exploring run** (200 positions per form) on that text, with
  donors and spans from the same FIT places. It showed value harm in M above noise in 24% of carried cells. Because
  a span fitted on its own donors overstates what they carry, the halves were split.
- **A second exploring run of the script as frozen**, same text, 400 positions per form: 90 pairs entered, 30
  scenarios, 2610 cells, 1638 scored, 1154 carried. Its numbers are beside each line and the bars were set after reading
  them. In it the drawn span's value harm passed the bar upward in 79 and downward in 77 of 1154 cells: swaps
  from other-value donors scatter more than swaps from same-value donors, both ways. The lines that count cells above
  the bar are therefore set against the drawn span or against the other side, never against 5%.
- A review of the design by the CIRISHolon session, on a description and not the code. Taken: M beside Q_G; the share
  in Q_G; "not carried" as a counted branch; the noise bar from two same-value sets; the sign line; three donors
  averaged; the none donors. Its expectation on record: the value sits in M more than in Q_G, and FOLD-2's swap
  measured presence.
- Nothing on the text named under Data: downloaded, digest taken, not read or counted.

## Data

Bytes 48,000,000 to 80,000,000 of `TinyStories-train.txt` (dataset `roneneldan/TinyStories`, revision
`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`), sha256 of the 32,000,000 bytes
`744731b232d1b37cf91be063be49b684a9974787853202c38ea8a4768318c076`. FIT = the first 16,000,000; SCORE = the second.
Windows that occur in the validation file (which the model was trained on) are dropped.

## Gates (the run is VOID if one fails)

- **G-SAME** a state replaced by itself changes the logit difference by no more than 1e-4, at every receiving place.
- **G-PLANT** with shuffled labels the median AUC over cells is between 0.45 and 0.55.
- **G-TEXT** of the cells whose window joint is held or independent on both FIT text and SCORE text, 90% or more
  carry the same label, on 100 cells or more.

## Lines

n is the number of carried cells. Every line has two branches, `holds` and `fails`; a line whose set is empty is not
scored. "Exploring" is the second exploring run.

**Is the value there, and where**
- **C1** G's window value is carried at A's place in half the scored cells or more. *Exploring: 1154 of 1638.*
- **C2** the answer span holds more of it than a drawn span of its rank: the AUC in Q_G is above the drawn span's in
  more than half the carried cells, and the median share in Q_G is 0.5 or more. *Exploring: 770 of 1154; 0.70
  (drawn 0.43).*

**What FOLD-2's swap measured**
- **P1** presence harm is above the value harm in Q_G in two thirds of the scored cells or more. *Exploring: 1396 of
  1638; medians 0.037 and 0.0012 nats.*
- **P2** taking G's word out of the window costs little: absence harm is above the bar in a fifth of the scored cells
  or fewer. *Exploring: 195 of 1638.*

**Does the reader use the value, and through which span** (cells the window holds, with 30 swaps or more)
- **Q1** through the answer span, little: the median slope in Q_G is under 0.1. *Exploring: 0.033.*
- **M1** through the fitted span, more: the median slope in M is 0.1 or more and at least twice that in Q_G.
  *Exploring: 0.158.*
- **T2** in M the model moves with the text in two thirds of those cells or more. *Exploring: 392 of 538.*
- **T3** and more often than in the drawn span, by 0.05 or more. *Exploring: 0.73 against 0.60.*
- **T4** in Q_G the model moves with the text in six in ten of those cells or more. *Exploring: 352 of 538.*

**Does the harm follow what the window says**
- **T1** in M, the median value harm in cells the window holds is twice that in cells it decides apart or more, and
  the share above the bar is 1.5 times or more. *Exploring: 0.0059 against 0.0014; 19% against 10%.*
- **F1** fit for purpose, in M: in cells the window decides apart, value harm in M is above the bar no more often
  than the drawn span's is in the same cells, plus 0.05. *Exploring: 31 of 297 against 18 (and 27 below the
  bar's negative).*
- **F2** the same in Q_G. *Exploring: 39 of 297 against 18: does not hold.*
- **F3** the drawn span shows no net harm: cells above the bar are no more than 1.5 times the cells below its
  negative. *Exploring: 79 and 77.*
- **S1** the story joints of FOLD-2 order the corrected harm: the median value harm in M in story-held cells is 1.5
  times that in story-independent cells or more. *Exploring: 0.0033 against 0.0031.*
- **O1** value harm in Q_G rises with the obliqueness of the two answer spans: Spearman 0.1 or more. *Exploring:
  0.04.*

## Odds, stated before the run

| line | C1 | C2 | P1 | P2 | Q1 | M1 | T2 | T3 | T4 | T1 | F1 | F2 | F3 | S1 | O1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| odds it holds | 0.90 | 0.85 | 0.95 | 0.85 | 0.85 | 0.80 | 0.75 | 0.70 | 0.65 | 0.70 | 0.50 | 0.35 | 0.80 | 0.10 | 0.15 |

What would count against the reading "FOLD-2's swap measured presence; a reader uses another scenario's value where
the window ties them, through a span that is not that scenario's answer span": P1 failing; T2 failing; Q1 failing
with M1 failing; S1 or O1 holding.

## Also reported, not staked

Every scored cell (the table in the result file). Value harm by story joint and by window joint in each span. The
window joint against the story joint. The twelve cells with the largest value harm in M. The angle of M to Q_G and to
the reader's own direction and span.

## Limits

- One model, one step, the last position, and a value defined as the last word of a scenario in 128 bytes. A value
  the model holds in another form (a referent, a tense held over sentences) is not this.
- M is fitted with the reader's answer centred out, and can still lie along directions the reader reads. That is the
  dependence being measured, and the sign line is what separates it from a span that merely disturbs the reader.
- Other-value donors differ from the receiver in more than G's value. The drawn span and the two-sided counts are the
  guard; the sign and the slope cannot be made by scatter.
- Not staked: any patch. Owed still from FOLD-2: the scale after step 12 held fixed.

## Files

`fold2b.py`, `fold2b_report.py` (committed with this file). Result: `fold2b_raw.json`, `fold2b_result.json`,
`FOLD2B_RESULTS.md`.
