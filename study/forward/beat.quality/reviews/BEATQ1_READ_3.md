# BEATQ-1, independent read 3 of the mend (PROCESS.md, a registration's life, step 5)

Plan read: `experiments/kindscope/PREREG_BEATQ1.md` at 509e36f6d56f193eec28d24a5deb0cd6df6fd88f. Also read: the
three reviews, reads 1 and 2, the three mend tables, the diff of mend 3 against 3d6053d, `PROCESS.md`, the context
file, and parts of CIRISHolon's `train.rs`, `beat.rs` and `examples/f2.rs` (read only). I had not seen the plan before
and wrote none of its reviews. One pass. The plan was not edited. No weights file or export was opened.

**Verdict: fix first.** Read 2's one blocking point and its two nits are answered in the text. No mend moved a bar,
dropped an answer or removed a gate. One hole is open that no review or read named: the gate table and the rules'
own VOID lists disagree on which red gate voids which rule, so two teams can give two answers to one set of numbers.
It is a mend of a few lines.

## What I ran

- `CIRIS_STUDY=/home/user/cirisai/cirisstudy-pin python3 tools/study/check_stake.py experiments/kindscope/PREREG_BEATQ1.md`:
  `serves yes`; `rules yes 6 rules with 24 answers`; exit 0.
- `python3 Audit/prereview_check.py experiments/kindscope/PREREG_BEATQ1.md` (under `slot`): `PASSED`, exit 0. Notes
  only: the eight branch blocks are not checked against the prose.
- `python3 -B /home/user/CIRISStudy/format/study.py check study/forward/beat.quality/records`: 21 records, 18 hold,
  3 pending, 0 fail.
- `drafts/PREREG_BEATQ1.draft3.md` against the plan at 3d6053d: byte-identical.
- numpy on the G-RULE constant sets: five `d_s` of 0.02 give a mean of exactly 0.02 and `sd = 0`; the AGREE constant
  set gives `SE = 0`.

## Read 2's points

| point | in the text | holds |
|---|---|---|
| 1 the non-finite clause against `SE = 0` | the paragraph after the stake block, section 2's common terms, section 3.3, G-RULE with four new sets and one new plant | yes. The order is finiteness, then the branch on `SE`. The empty plants of R5d, R6c, R7g and R8d read LEVEL. The new plant (no `SE = 0` branch) turns the zero sets to `-VOID`, so it convicts |
| nit 2 R8e's "exactly" | "about", with the condition on a row's sum and a red count of zero | yes; `(1 − 1e-6) / (1 − 2.0e-5) − 2.4e-6 = 1 + 1.66e-5` |
| nit 3 whose `arm` seeds the null | section 3.5 and the sheet: from the manifest, never the slot | yes |

Degenerate cases tried against the rules: all `d_s` zero (LEVEL), all equal and non-zero (the side of `m`), NaN or
infinity (`-VOID`), a refused file (C1 red, or under five pairs: `-VOID`), CALNULL's counts 0, 1 to 9, 10 (they
partition). One answer in each. The case that fails is a red gate, below.

## Still open

1. **The gate table and the VOID lists name different gates.** Where: section 6, column "serves", against the
   parenthesised list in each rule of section 3. Section 6 (opening of section 3, and section 9: "A red gate stops the
   rules it serves (section 6)") and each rule's own list both claim to decide `-VOID`.
   - CHANNEL's list is `C1, C4, C6, R7c, R7d, R7e, R7h, G-RULE, S1`. The table says C2, C3 and C5 serve **all**. A
     trained model at 3.0 bits or over (C5 red), or a printed score that does not match (C3 red), reads
     `CHANNEL-VOID` by the table and `CHANNEL-A-MORE`, `-LEVEL` or `-A-LESS` by the rule.
   - R7f serves "the read-out of R5d, R6c, R8d" by the table. It is in AGREE's list and not in FAR's, MEM's or CAL's.
     R7f red with R5d green voids FAR by one reading and not by the other.
   - C3b serves FAR and MEM by the table. The range "C1 to C6" in AGREE's and CAL's lists takes it in.
   - R8d serves CAL by the table and C4 serves the paired rules. CALNULL's "VOID as CAL" adds both to CALNULL.

   **Fix:** write each rule's list gate by gate, with no range, and make the table's column the same sets. The stricter
   union voids more and reads nothing more: CHANNEL adds C2, C3, C5; FAR, MEM and CAL add R7f; AGREE and CAL either
   name C3b or leave it out in both places; the table's R8d and C4 rows add CALNULL.

## Nits (not blocking; fix them in the same mend)

2. C4 states its floor as `|d_s| ≤ 1e-12`. AGREE has no `d_s`. Write "for AGREE, `|G|` and every `|G_(i)|`".
3. C4's MEM plant, "T read at draw indices shifted by one": a cyclic shift leaves the mean over the set unchanged and
   the plant is not caught, so the run does not start. Write "draws 1 to 23,999, draw 0 left out".
4. R7h is the one carried plant whose two slots are two different trained models. Its A-MORE and A-LESS each need the
   planted channel to exceed the other arm's unplanted channel, which is unread (the class of HOLES 5). If it does not,
   the run stops at the gate; no false answer follows. Using the unplanted (a) files in the other slot, as R5d, R6c and
   R8d do, removes the dependence and gives an empty plant.
5. `score400` is "ORIGIN-1's 400 scoring windows". C1 recomputes the starts, and the plan does not give the rule.
   Write it: `numpy.random.default_rng(20261208).choice(len − 128 − 2, 400, replace=False)`, as
   `origin_measure.py` draws them, and put it in the sheet.
6. "What is not claimed" says the fast predictors "are read by BEATQ-3". I found no `PREREG_BEATQ3.md` in the
   worktrees under `/home/user/rt`. Write "are left to BEATQ-3".

## Could a second team run it from this text

Yes, with CIRISHolon's exporter and the options section 9 lists, apart from item 1 (which answer a red gate gives) and
the cross-reference of item 5.

## What I did not check

The exporter does not exist, so C1 to C3 are unread against its code. I did not recompute the simulations or the
counts of the texts (reads 1 and 2 ran the count script; the reviews recomputed the rates). I did not open the cited
papers. The clone is shallow, so I ran no history check.
