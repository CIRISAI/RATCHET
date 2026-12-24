# BEATQ-1, independent read 1 of the mend (PROCESS.md, a registration's life, step 5)

Plan read: `experiments/kindscope/PREREG_BEATQ1.md` at 10f1c8cc4f861c4d30422d9ebfea142dbe81b930, whole. Also read:
draft 1 (`experiments/kindscope/drafts/PREREG_BEATQ1.draft1.md`), the three reviews (`BEATQ1_REVIEW_HOLES.md`,
`BEATQ1_REVIEW_RELATIONAL.md`, `BEATQ1_REVIEW_BARS.md`), the mend table, `PROCESS.md` and the context file. I had not
seen the plan before and did not write its reviews. One pass. The plan was not edited. No model, weights file or export
was opened.

**Verdict: fix first.** The mend answers every hole of the three reviews. No rule was weakened, no bar was moved and
no answer was dropped. Three items are still open (1 to 3 below). Each is a sentence or a file, and each can turn a
gate red or leave a number with no traceable source. Fix them, then this text can go to the research lead to freeze.

## What I ran

- `CIRIS_STUDY=/home/user/cirisai/cirisstudy-pin python3 tools/study/check_stake.py experiments/kindscope/PREREG_BEATQ1.md`:
  `serves yes`; `rules yes 6 rules with 24 answers, each with a chance or the reason there is none`; exit 0.
- `python3 Audit/prereview_check.py experiments/kindscope/PREREG_BEATQ1.md`: `PASSED`, exit 0. Notes only: the eight
  branch blocks are not checked against the prose, and six numbers with units sit outside a numbers block (95 %,
  4.1 GB, 52 MB, 79 MB, 197 MB, 49 MB).
- I diffed draft 1 at 276edfd against `drafts/PREREG_BEATQ1.draft1.md`: they are byte-identical, so the earlier draft is
  kept unchanged.
- I diffed the stake block at 19af3e0 against 10f1c8c: the 24 answers, the 24 chances and `expected:` are unchanged,
  and every bar is still `t > 2` / `t < −2` (also the prereview regions). Only `rerun:` changed: it gained the
  export script, as HOLES 10 asked.
- I simulated the draw rule of the calibration null (item 1): 20,000 rows of f32 log-softmax on 256 logits, summed in
  f64. Mean |1 − sum| is 6.5e-8, and the row sums to less than 1 in 49.9 % of rows. Over 200 × 51,200 draws that is
  about 0.33 draws a model where no byte reaches `u`. C2's own bound allows up to 2e-5 a row, about 200 such draws.
  This is measured on made logits on this machine, not on any model.

## Every hole against its fix

I looked for each fix in the text, not in the mend table.

| hole | found in the text | holds |
|---|---|---|
| HOLES 1 FAR's name confound | 3.1: `F` within (name, bin) cells; R5c's second made file (cost by name alone) reads 0 in the staked form and −0.0376 name-blind; R5c-NAMES in section 10 | yes |
| HOLES 2 CAL's sharpness floor | 3.5: `K = ECE − N̄`; section 0 proves `E[K] = 0` for a calibrated model; P-CAL-FLOOR in G-RULE; R8d's fault includes raw ECE | yes |
| HOLES 3 CHANNEL is not between seeds | 1 (table), 3.4, section 9 item 4, the not-claimed list | yes (option ii, with reasons; the choice goes to the lead) |
| HOLES 4 no rule-step gate | G-RULE in section 6 with the CAL sign plant; listed in every rule's VOID list | yes |
| HOLES 5 / BARS 7 R7d plant needs an unread value | R7d plants R7c's channel weights (0.985 by construction) | yes |
| HOLES 6 target-only files not tied to windows | `logp64.f32`; C2 extended; new C3b with a one-row-shift plant | yes |
| HOLES 7 regenerated starts | C6 against the trainer's step-0 file, plant: the "windows" key | yes |
| HOLES 8 / RELATIONAL 2 position split; reader | 3.3: after `ln_f`, centred within each position; section 4 row 2 states the reader; R7f ties the read-out | yes |
| HOLES 9 C4 plant for FAR alone | C4: one asymmetric plant a rule | yes |
| HOLES 10 files outside the repository | section 9, "What is kept"; `beatq1_exports.sh` in `rerun:` | yes |
| HOLES 11 labels | section 5 uses only the four labels | yes |
| HOLES 12 READ.md not on the branch | cited by commit and blob; section 9 item 9 brings it over before the freeze | yes, as a precondition of the freeze (see below) |
| HOLES 13 / RELATIONAL 8 three differences at once | 2, 3.2, 3.4, not-claimed list, arm (e) named | yes |
| RELATIONAL 1 plants built where the rule reads | R5d, R6c, R7g, R7h, R8d, carried one state below the read; section 8 rewritten | yes. I checked the signs: R5d raises the target log-probability at second mentions, so `F_a` rises and the result is A-MORE; R6c lowers (a)'s T bits, so `M_a` rises; R7g gives less noise in (a), so `A > B` with `A0 = B0`. All three convict as written. See nit 5 on R8d |
| RELATIONAL 3 AGREE not exercised; its null | R7g; `A0`, `B0` named as the null; 0.1935 kept as R7b only; outlying-seed rates 0.063, 0.066 | yes |
| RELATIONAL 4 MEM resolution | all 24,000 draws; overlap counted; window-sampling error printed; R6c | kept in part with reasons: the look at seed 9 before the freeze is refused under BARS 4 and the order of PROCESS.md. The reason holds: a chance restated after a look would be set with a value in view |
| RELATIONAL 5 / BARS 10 the turn called orthogonal | section 0: a permutation plus learned scales | yes |
| RELATIONAL 6 / BARS 3 the LEVEL wording | section 2: `m ± 2.776 SE`; LEVEL worded within 2 SE; 1.30 sd as design power only; AGREE's power simulated | yes |
| RELATIONAL 7 distribution-free p | sign-flip p with the 0.0625 floor; 252-split permutation p for AGREE | yes |
| RELATIONAL 9 fresh reader, 127 bytes | 2, 4, not-claimed list | yes |
| RELATIONAL 10 exports tied to arm and seed | C1 extended, plant: (a)'s stride export in (b)'s directory | yes |
| RELATIONAL 11 label and 4.44 | row 1 by construction; byte-pair table 3.311 in C5 | yes |
| BARS 1 FAR plant sign | section 10: P-FAR-UP subtracts from (a)'s second-mention bits | yes |
| BARS 2 R5c tolerance | bin-only cost; 1e-6 from the derived 9.5e-7 | yes |
| BARS 4 forms with seed 9 in view | header, "What is fixed by this text, and when" | yes |
| BARS 5 f64 | section 6 and the sheet | yes |
| BARS 6 run count and cost | 60 runs, 0.10 s a window, one timed export before the staked run | yes |
| BARS 8 R7f, R8c, seeds, `|channel|` | Higham bound; four SE plus Goldstein; seeds listed; R7c on `|channel|` | yes |
| BARS 9 D1 carries no gap | 3.2; section 9 (needs) | yes |
| BARS 10 digest, counts | digest in full; 11,942 / 48,075 / 53 | yes |

**Exactly one answer for each rule.** VOID is checked first (stated once after the block and in every rule). The
three t-regions partition the real line, and `SE = 0` is handled. CALNULL's three counts partition 0 to 10. One edge is
left open: a non-finite `t` (nit 6).

**Every gate has a plant that convicts it.** I read all 27 rows of section 6. Each plant breaks the thing the gate reads
and makes its criterion fail. The exception is the condition in nit 5.

**Could a second team run it from this text?** Yes, given CIRISHolon's exporter with the options section 9 lists. Two
cross-references are needed: `score400` is ORIGIN-1's rule, and `ln_f`'s epsilon is in beat.rs. Both are named. The
three open items below are where two teams following this text could still part ways.

## Still open

1. **The calibration null's draw is undefined when a row sums to less than `u`.** Where: 3.5, "The sampling null"
   ("the outcome the first byte whose cumulative `P` in byte order reaches `u`"), and the sheet's "the null's draw
   rule". `P = exp(logp)` in f64 sums to 1 only within C2's 2e-5. When the sum falls short of `u`, no byte reaches it.
   The simulation above puts this at about 0.33 draws a model on made logits, and up to about 200 under C2's bound.
   Two instruments built from the sheet can settle the case differently. S1 then goes red on `null_mean` or
   `null_p95`, and CAL and CALNULL read VOID for a reason that is not in the plan. **Fix:** state the rule in 3.5 and in the
   sheet. For example: "each row's `P` is divided by its f64 sum before the cumulative sum, and the same normalised
   `P` is used for `ECE`, `N̄` and `E0`". Or: "if no byte reaches `u`, the outcome is byte 255". Then add the case to
   R8c's or S1's made inputs (a row summing to `1 − 1e-5` with `u` above it).

2. **C3's scope does not exclude the starts.** Where: section 6, C3 ("the instrument's bits a character on `score400`
   equals the trainer's printed four-decimal score"; serves "all"). The ten starts and the two exploring starts are
   exported on `score400` (section 9, the cost table), but no trainer prints a score for a start. Read as written, C3
   cannot be green on a start's directory, and a red C3 voids every rule. **Fix:** scope C3 to trained models
   ("every trained model and the exploring pair"). Say that a start's files are tied by C1 and C6. Or name the
   number a start is checked against, such as the trainer's step-0 printed loss, if section 9's needs list asks for it.

3. **The text counts have no file behind them.** Where: section 0, "The texts, not any model" ("by a script that reads
   the text alone"), and the numbers block entries sourced "derived: … this plan's look at the text" (339, 3,296,
   11,942, 12,468, 0.0376, 3.311, and 664 cells and 48,075 letters in the prose). These numbers serve as the plan's
   expected counts and R5c's planted value (−0.0376). The script that made them is not named or kept. A second team
   can rebuild most of them from the rules. The byte-pair figure needs its exact recipe: how the first byte of the
   text is scored, and whether the table conditions on one previous byte. **Fix:** commit the counting script beside
   READ.md in the pre-freeze commit that section 9 item 9 already owes (it reads text only, not models, so the rule
   "committed alone before any code" is not crossed by the plan's own commit). Name its path and the byte-pair
   recipe in section 0, and point the numbers block's sources at it.

**Precondition of the freeze, already in the plan.** READ.md (and, with item 3, the counting script) must be on
`plan/beatq1` before the freeze commit. The freeze commit changes only the status lines, so it cannot carry them.

## Nits (not blocking)

4. The mend table's AGREE power row says "0.49 to 0.85 at 3". Section 3.3's figures at 3 SD are 0.78, 0.82, 0.49, 0.81
   and 0.84, so the range is 0.49 to 0.84.
5. R8d's direction depends on the exploring model's own calibration. Multiplying the logits by `κ ≈ 2` makes (a)'s
   slot worse only if the model's calibrating temperature is not near 1/2, and that has not been read (the same class
   as HOLES 5, which the mend fixed for R7d). The risk is low, but the gate's pass then rests on an unread property.
   **Fix:** state the dependency, and either take `κ_s` larger (for example 4 (1 + 0.1 e_s)) or plant a temperature in
   both directions and require `K` to rise in each.
6. A non-finite `t` or `d_s` falls to "LEVEL otherwise", because NaN fails both comparisons. An example is a model
   whose FAR cells are empty on R5d's 2,000 windows. **Fix:** "a non-finite `d_s` or `t` reads `-VOID`, with the
   number".
7. C1 writes TinyStories-valid's digest as `94e43181…`. The full value is
   `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4` (as in `PREREG_CAL1.md` line 15); write it in
   full, as the scoring text's now is.
8. Six numbers with units sit outside a numbers block (the prereview note above). Put the size figures in the numbers
   block as derived from the arrays' shapes.

## What I did not check

The exporter does not exist, so the file formats and C1 to C3 are unread against code. I did not recompute the
simulations (the power table, the jackknife rates, AGREE's power). The three reviews recomputed them and agree with the
plan. I did not open the cited papers. The clone is shallow, so I ran no history check.
