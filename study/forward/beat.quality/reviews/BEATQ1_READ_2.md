# BEATQ-1, independent read 2 of the mend (PROCESS.md, a registration's life, step 5)

Plan read: `experiments/kindscope/PREREG_BEATQ1.md` at 3d6053da06bf145174e6a7838889b6bac2733127, whole. Also read:
drafts 1 and 2 (`experiments/kindscope/drafts/`), the three reviews (`BEATQ1_REVIEW_HOLES.md`, `BEATQ1_REVIEW_BARS.md`,
`BEATQ1_REVIEW_RELATIONAL.md`), the first independent read (`BEATQ1_READ_1.md`), both mend tables, `PROCESS.md` and
the context file. I had not seen the plan before and wrote none of its reviews. One pass. The plan was not edited. No
model, weights file or export was opened.

**Verdict: fix first.** Every hole of the three reviews and every point of read 1 is answered by a change I found in
the text. No rule was weakened, no bar moved and no answer dropped. Mend 2 added one sentence that contradicts a rule
already in the plan: the new "not finite reads `-VOID`" clause catches the `SE = 0` case, which section 2 sends to
LEVEL or a side. As written, the empty plants of four carried-plant gates must return LEVEL and the clause makes them
return `-VOID`. The fix is one sentence and one G-RULE row (item 1 below). Once it is in, I would let the research
lead freeze this text.

## What I ran

- `CIRIS_STUDY=/home/user/cirisai/cirisstudy-pin python3 tools/study/check_stake.py experiments/kindscope/PREREG_BEATQ1.md`:
  `serves yes`; `rules yes 6 rules with 24 answers, each with a chance or the reason there is none`; exit 0.
- `python3 Audit/prereview_check.py experiments/kindscope/PREREG_BEATQ1.md`: `PASSED`, exit 0. Notes only: the eight
  branch blocks are not checked against the prose. The unit numbers outside a numbers block that read 1 noted are gone.
- `diff` of `drafts/PREREG_BEATQ1.draft1.md` against the plan at 276edfd, and of `drafts/PREREG_BEATQ1.draft2.md`
  against the plan at 10f1c8c: both byte-identical. The earlier drafts are kept unchanged.
- The stake block at 19af3e0 against 3d6053d: the 24 answers, the 24 chances and `expected:` are unchanged. Only
  `rerun:` changed, in mend 1, gaining the export script. Every bar is still `t > 2` / `t < −2`.
- `git hash-object` of `study/forward/beat.quality/READ.md` on this branch: 1ba566b4aa657ed95db8e02bf26ee4d2d230216f,
  the blob the header names.
- `beatq1_textcount.py` on the two texts (`/home/user/data/tinystories-score/TinyStories-train.80000000-82000000.bin`,
  `/home/user/data/tinystories-valid/TinyStories-valid.txt`), run under `slot`. Both sha256 match the plan's. It printed
  every count section 0 states: 41,576; 339 names, 15,942 occurrences, Lily 3,021, Timmy 1,040, Tom 974, Ben 874;
  classes 1,123,946 / 367,325 / 493,113 of 1,984,384; mentions 11,942 / 3,296 / 53 with letters 48,075 / 13,331;
  245 distinct names; 664 cells holding 12,468 of 13,331 letters; R5c's second file −0.037593 name-blind and 0.0
  within name; byte-pair table 3.3112. Measured on this machine, text only.

## Read 1's points against the text

| point | found in the text | holds |
|---|---|---|
| 1 the null's draw is undefined on a short row | 3.5 "The probabilities, normalised": every quantity uses `P = exp(logp) / Σ exp(logp)` in f64; the draw falls back to the highest byte with `P > 0`; the same rule in the sheet (section 7); new gate R8e with a plant; R8e in CAL's VOID list, and CALNULL's VOID is "as CAL" | yes. R8e's plant convicts: with the row unnormalised and `u = 1 − 1e-6`, no byte is reached; a planted instrument that falls back to byte 255 differs from the normalised rule's byte wherever byte 255's normalised share is under 1e-6, which is almost every position of a model trained on ASCII text |
| 2 C3 cannot be green on a start | C3's score half scoped to trained models; the bit-for-bit half on every model; starts tied by C1, C6 and R7f, and R7f now runs on the starts' `score400` files | yes. A start's forward pass is the same exporter code that C3 checks on the trained models, and C1 ties its weights file |
| 3 the text counts have no file | `study/forward/beat.quality/beatq1_textcount.py`, committed with READ in bc530e8; its path, command and the byte-pair recipe in section 0 | yes; it reproduces every count (above) |
| nit 4 AGREE's power range | Mend 1 table reads 0.49 to 0.84 | yes |
| nit 5 R8d rests on an unread temperature | `κ_s = 4 (1 + 0.1 e_s)` and `(1/4) (1 + 0.1 e_s)`, each must return A-WORSE, swapped A-BETTER | yes. Stronger than before. The remaining dependence (the model's own calibrating temperature inside 1/4 to 4) is stated |
| nit 6 a non-finite `t` falls to LEVEL | the paragraph after the stake block, section 2's common terms, G-RULE's NaN and infinity sets | the hole is closed, but the wording opens item 1 below |
| nit 7 the valid text's digest | written in full in C1 | yes |
| nit 8 unit numbers outside the numbers block | nine entries added to section 10's numbers block, each with its derivation; I checked 52,428,800, 78,643,200, 196,608,000, 49,152,000 and the 4.14e9 total | yes |
| RELATIONAL 4's look at seed 9 | kept as mend 1 left it, with the reason | yes, the reason holds (a chance restated after a look would be set with a value in view) |

The rows of read 1's table for the three reviews still hold at 3d6053d: mend 2 touched none of those fixes except C3,
R7f and R8d, and each of those changes makes the gate cover more, not less.

## Did a mend weaken anything

No. The stake block is unchanged. C3 is narrower in scope, but as written before it could not be green on a start at
all, and the starts are now tied by three named gates. R8d is planted in two directions where it was planted in one.
The normalisation of `P` is a definition, made before any instrument exists and before any look. One gate (R8e) and
one VOID condition were added.

## Still open

1. **The non-finite clause contradicts the `SE = 0` rule, and four gates' empty plants read `-VOID` as written.**
   Where: the paragraph after the stake block ("any value it reads (... `SE`, `t` ...) is not a finite number"),
   section 2's common terms (the same sentence, "a non-finite `t` never falls to LEVEL"), and the Mend 2 table's row
   for nit 6. Section 2 also says `t = m / SE`, and "If `SE = 0`, the answer is LEVEL when `m = 0` and one-sided by the
   sign of `m` otherwise". When `SE = 0`, `t` is `0/0 = NaN` or `±∞` in IEEE arithmetic (numpy gives both). The new
   clause is checked first, so it sends the case to `-VOID`; the older sentence sends it to LEVEL or a side. Two
   teams can read the same text and part ways, so "exactly one answer can come true" does not hold for this case.
   It is not rare in this plan. The empty plants of R5d, R6c, R7g and R8d put the same files in both slots. Then every
   `d_s` is exactly 0 (for CAL too, since C4 makes the null's seed follow the model's arm, so both slots draw the same
   null), `SE = 0` and `t = NaN`. Each gate requires LEVEL there, so under the new clause each gate goes red and, by
   section 6, the run does not start. **Fix:** in both places, say that `t` is formed only when `SE > 0`; that when
   `SE = 0` the `SE = 0` sentence decides and `t` is not read; and that the finiteness check covers the per-model
   values, `d_s`, `m` and `SE` (and `t` when it is formed). Add two sets to G-RULE: all five `d_s` equal to 0 must
   return LEVEL, and all five equal to one positive number must return the A-MORE word (A-BETTER for CAL). Plant for
   those rows: `t` formed as `m / SE` without the `SE = 0` branch (the zero set then reads `-VOID`).

## Nits (not blocking)

2. R8e says each shifted row's f64 sum is "`1 − 2.0e-5`, C2's edge". In f32 the shift is rounded and the exported rows
   already differ from one by up to C2's bound, so the sum is about `1 − 2.0e-5`, not exactly. The plant needs only
   that the sum is under `u = 1 − 1e-6`, which holds for any row C2 passes by a margin over `1e-6`. Write "about" and
   state the condition the plant needs.
3. The calibration null's seed is `20261224 + 1000 × arm + seed`. C4 and R8d are green only if `arm` is the model's arm
   (from its manifest), not the slot the model is read in. C4's plant ("the null drawn with the seed formula of the
   other arm") implies this. Say it in 3.5 and in the sheet.

## Could a second team run it from this text

Yes, given CIRISHolon's exporter with the options section 9 lists, once item 1 is fixed. The text counts can now be
made again from a named script, and the draw, the normalisation and the starts' ties are written down. Item 1 is the
one place left where two teams that follow the text exactly would get different answers, and one of the two readings
stops the run at its own gates.

## What I did not check

The exporter does not exist, so the file formats and C1 to C3 are unread against code. I did not recompute the
simulations (the power table, the jackknife rates, AGREE's power); the three reviews recomputed them and agree with
the plan. I did not open the cited papers. The clone is shallow, so I ran no history check.
