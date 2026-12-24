# BEATQ-1, independent read 4 of the mend (PROCESS.md, a registration's life, step 5)

Plan read: `experiments/kindscope/PREREG_BEATQ1.md` at bdb2b8523bda4190c1e53f9f3ccc79a4fb0b1eae. Also read: reads 1 to 3
(read 3 whole, the earlier two and the three reviews by search), the four mend tables, the stake blocks of draft 1,
draft 4 and the plan, `PROCESS.md`, the context file, and parts of CIRISHolon's `train.rs`, `beat.rs`, `data.rs` and
`examples/f2.rs` (read only). I had not seen the plan before and wrote none of its reviews. One pass. The plan was not
edited. No weights file or export was opened.

**Verdict: fix first.** No mend moved a bar, changed a chance or dropped an answer: the stake block of draft 1 and of
this text differ in the `rerun:` line alone. Read 3's one blocking point is answered for five rules of six; CALNULL
still has two maps. Two further holes are open, both about CAL and CALNULL. Each mend is a few lines.

## What I ran

- `check_stake.py`: `serves yes`; `rules yes 6 rules with 24 answers`; exit 0.
- `Audit/prereview_check.py` (under `slot`): `PASSED`. Notes only: the branch blocks are not checked against the prose.
- `study.py check study/forward/beat.quality/records` (under `slot`): 21 records, 18 hold, 3 pending, 0 fail.
- A script that reads each rule's `-VOID` list and the column "serves" of section 6 and compares the two sets: FAR,
  MEM, AGREE, CHANNEL, CAL agree; CALNULL differs by R7f.
- numpy on a made start (51,200 positions, logits normal with spread 0.3; a start's are about `0.02 × √192 = 0.28`):
  largest probability 0.020; bin 1 has `v_k = 0` and third moment 0; R8c's Goldstein term is NaN.

## Still open

1. **R7f's row does not name CALNULL.** Where: section 6, row R7f ("AGREE; FAR, MEM and CAL") against section 3.5,
   CALNULL's list (R7f in it) and the paragraph after the stake block ("The two are one map"). R7f red with every other
   gate green gives `CALNULL-VOID` by the rule and `CALNULL-ALL-OVER`, `-SPLIT` or `-ALL-UNDER` by the table. The Mend
   4 table says the column names the same sets. **Fix:** "AGREE; FAR, MEM, CAL and CALNULL".

2. **R8c is not defined on a start, and as written it goes red on one.** Where: section 6, R8c ("on every model");
   section 3.5 (`E0`); section 7 (`E0` is keyed for `<arm>.s<seed>.start` too). In this plan "every model" includes
   the starts (C3 and R7f say so in those words). A start's probabilities all lie under 0.05, so nineteen bins are
   empty and each term `(Σ E|X − q|³) / v_k` is `0 / 0`. `|N̄ − E0| ≤ NaN` is false: R8c is red, and CAL and CALNULL
   read `-VOID` on every run. A team that skips empty bins, or reads R8c on the trained models alone, reads them green.
   Two answers from one set of numbers. In the one bin that is not empty on a start, `q` is one up to rounding, so
   `v_k` is a rounding residue and `sqrt(v_k)` in `E0` can be the root of a negative number. **Fix:** "R8c: on every
   trained model"; in 3.5 and in the sheet, "a bin with no pair at a position adds nothing there; `v_k` below zero is
   taken as zero; a bin with `v_k = 0` adds nothing to `E0` or to Goldstein's sum".

3. **No gate shows CALNULL returning `CALNULL-SPLIT` or `CALNULL-ALL-UNDER`.** Where: section 2 ("gate G-RULE shows
   every rule returning each of its answers at `n = 5`"), section 6 (G-RULE), section 10. The one CALNULL plant is
   `P-CALNULL-TEMP`, which must return `CALNULL-ALL-OVER`, the expected answer (chance 0.80). G-RULE's two faults are
   in CAL's sign and in `t`. An instrument whose count is always ten, or whose count is taken against `N̄` in place
   of the 95th percentile, passes every gate: R8a and R8b test `ECE` against the percentile in their own code, not the
   rule step's count. Section 2's sentence is false for this rule. **Fix:** add to G-RULE three made sets of ten
   `(ECE, p95)` pairs: all under returns `CALNULL-ALL-UNDER`; five over and five under returns `CALNULL-SPLIT`; ten
   with `ECE` equal to p95 returns `CALNULL-ALL-UNDER` (equal is not over). Plant: the count taken against `N̄`, on a
   set whose values lie between `N̄` and p95.

## Nits (not blocking; fix them in the same mend)

4. C3b reads `win[p + 1 + o]` for `o = +1`; at `p = 127` that is index 129, outside the 129-byte window. Write "over
   rows 0 to 126" for all three offsets.
5. The five H lists have no named maker: `beatq1_exports.sh` holds exporter commands, and `rerun:` runs it first. C1
   takes H's starts "from the list", and R6a checks only that they share no byte with a drawn window, so a list that is
   not the first 24,000 kept candidates passes every gate. **Fix:** name the command that writes the lists, and have
   R6a require each list equal to the recomputed one.
6. `rerun:` does not run `beatq1_b.py`, so the line as written gives S1 nothing to compare unless `beatq1.py` calls it.
   Add it to the line, or say that `beatq1.py` runs it.
7. R5d: the (b) slot is "the unplanted files". Say "on the same 2,000 windows", as R6c says for its 500 and 500.

## Degenerate cases tried against the rules

All `d_s` zero (LEVEL, by the `SE = 0` sentence); all equal and not zero (the side of `m`); NaN or infinity in a value a
rule reads (`-VOID`); a refused file (C1 red, or under five pairs: `-VOID`); CALNULL's counts 0, 1 to 9 and 10, and
`ECE` equal to p95 (not over). One answer in each. The cases that fail are points 1 and 2.

## Could a second team run it from this text

Yes, with CIRISHolon's exporter and the options section 9 lists, apart from points 1, 2 and 5.

## What I did not check

The exporter does not exist, so C1 to C3 are unread against its code. I did not recompute the simulations or the counts
of the texts (reads 1 and 2 ran the count script; the reviews recomputed the rates). I did not open the cited papers. I
did not read whether a trained model has an empty bin. The clone is shallow, so I ran no history check.
