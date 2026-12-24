# BEATQ-3, review at step 4: every number (bars, tolerances, counts, seeds, chances, costs)

Plan read: `experiments/kindscope/PREREG_BEATQ3.md` at 58c6920c0a74b42ef286ead445ac536e5586be24. One pass. I did not
edit the plan and did not open the other reviews. No model weights and no log-probabilities of any predictor were
opened. No class split of the floor P was computed; only the totals of the two counted tables, which the plan states.

**Looked at by this review, for the mend to list:** the last lines of the scheduler logs `f2-a-s1.log`, `f2-b-s1.log`,
`x9-a.log`, `x9-b.log` (totals 1.6291, 1.6760, 1.6379, 1.6734), and CIRISHolon's uncommitted KD lane at
`refs` commit 8beefff31 (`examples/kd.rs`, `src/kproc.rs`: code, no scores) and lane `armf` (`train.rs`, `beat.rs`).

**Verdict: fix first.** Holes 1 to 5 block the freeze. The counts and most of the arithmetic reproduce.

## The two checkers, as run here

- `check_stake.py` (CIRIS_STUDY at the pin), exit 0:
  `serves  yes  task: issue #45, rows 5, 6 and 8, on the fast predictors`;
  `rules   yes  8 rules with 32 answers, each with a chance or the reason there is none; runs: 5 seeds of each of K (...)`;
  `no report given: 'answer', the commit and the times were not looked for`.
- `Audit/prereview_check.py`, exit 0: `PASSED PREREG_BEATQ3.md (its own arithmetic is consistent; this is not a review)`,
  with ten notes (eight of 6 outcomes, two of 4) that each branch outcome space is the draft's own declaration.

## What reproduces

- Section 0's script has the stated sha256 (d9d0dedc…9228) and prints 339 names, IN 1,077,623, ST 355,348, MN 61,614,
  OT 489,799, sum 1,984,384.
- `beatq1_textcount.py`: 339 names; 15,942 occurrences; Lily 3,021; first 11,942 (48,075 letters), second 3,296
  (13,331), neither 53 (208); 664 cells with 12,468 second-mention letters; inside 1,123,946; R5c's -0.0376.
  48,075 + 13,331 + 208 = 61,614. 0.26 to 2.19 is the pooled per-bin index difference, reproduced.
- Byte-pair table: 3.3111547 on the stride bytes, 3.3111750 as a stream. Byte table: 4.4466428 and 4.4466177.
- Both text sha256, the kernel column of REASON.md 6.3 (47,892, 63,556, 156,722, 108,911, 112,486), 20,296,
  8,580 to 21,180, 3,588,096. ORIGIN-1's `"void": true`. Issue line 25.
- t law: P(|t| > 2) = 0.11612; 2.776 is the 0.975 point; 1 - (1 - p)^6 = 0.523; 6p = 0.697; 2/32 = 0.0625.
- Power table, simulated with 4,000,000 draws: 0.235, 0.544, 0.823, 0.958, 0.994; wrong side 0.0074, 0.00044,
  1.4e-5. Within simulation error of the plan's.
- D1 t = 50.91, D2 t = 0 and -14.14, the section 10 plants t = 5.657, sd of e 0.7906, SE 0.35355 σ. D3's five
  identical values give sd exactly 0 in f64.
- R8a 0.00033 (plan 0.0003); 0.95^10 = 0.599; normal tail at 4 sd 3.17e-5; 2×40×2^-24 = 4.77e-6; 295u = 1.758e-5;
  6/32 and 20/32.
- Costs: 1.07 s, 41.4 s, 128 s, 4.14 min, 12.8 min, 17.1 min; F 40 s, 25.8 min, 80 min, 26.5 min; 155, 400, 133,
  692 min = 11.5 h.
- Chances: each of the eight rules sums to 1.00; every expected answer is among its rule's answers and is that rule's
  most likely one.
- Bars: t = ±2 is REASON.md 6.2's, one half is D1's. No bar was set from a predictor's class split; I found no printed
  score of K or F.

## Holes

**1. H is not held out for arm (f). BLOCKS.** Lines 268-269 (H: BEATQ-1's list, 129 bytes from every drawn start),
445 (R: "T and H are the same windows"), 453 ("FMEM reads the first 129 bytes"). Arm (f) trains on 385 symbols from
each draw (REASON.md 6.2; `beat.rs` `window_len`, `train.rs` `draw_window` on lane armf), that is bytes [s, s+385).
BEATQ-1's H only keeps a start 129 bytes from s. By the count of draws, an H window shares bytes with F's training with
chance 1 - exp(-24,000 × 256 / 19,446,766) = 0.27. F's "held-out" set is 27 % partly trained, so M_F is biased down
and FMEM is biased toward FMEM-LESS; R6a passes while this happens.
Fix: a third H list per seed that keeps h only when h is outside (s - 129, s + 385) for every draw s, used for F, A
and K alike (keep chance exp(-24,000 × 513 / 19,446,766) = 0.53, about 80,000 candidates for 24,000). It is a new A
export; add its cost to section 9. R6a checks the 385-byte span; plant: BEATQ-1's H offered for F.

**2. K does not draw arm (a)'s windows: KMEM is red as the code stands. BLOCKS.** Lines 226-227, 445, 519, 626.
CIRISHolon's KD trainer draws from the stream (`seed`, key "kd windows") (`examples/kd.rs`, `train_run`); arm (a)
draws from key "windows" (`examples/f2.rs` line 35). Gate R6a therefore fails on every seed and KMEM reads KMEM-VOID.
The chance staked for KMEM-VOID is 0.10. R6a's own plant ("a K export whose draws come from another stream key") is
what KD does today.
Fix, one of two, before the freeze: (i) CIRISHolon's KD gains a window-key option and the five seeds are trained with
"windows" (a request the lead orders, section 9 item 2); or (ii) T_K is K's own draws and H is built against the union
of A's and K's draws, with R6a restated. Name which.

**3. K's recipe is misstated. BLOCKS.** Lines 219-221 and 469-470: "ORIGIN-1's recipe (... AdamW 3e-3 ...)".
REASON.md 6.3 row KD: "the rate chosen among four rates the lane names before its sweep"; `kd train` takes `--rate`,
and `recipe(steps, lr)` changes it. The plan also does not say which KD result names the shape: KD has eight cells
(four shapes at 1,500 and 6,000 steps) and scores on the scoring windows, and "its best" does not say at which length.
Fix: state "the rate KD's sweep names on held-out training windows" with the rate written in by the mend; state that
the shape is the least bits among the four 1,500-step cells of seed 9 on `score400` (or the lead's other choice), and
that seeds 1 to 5 use that shape and rate. The labels (section 5) carry the same words.

**4. Gates and rules do not map onto each other. BLOCKS.** Section 6 says it maps gates to rules; the VOID lists
(lines 370-371, 395-396, 432-433, 450-451) disagree with it.
- R5d serves KFAR and FFAR (line 518) and is in neither VOID list (FFAR is "the same"). A red carried plant leaves the
  far rules readable.
- D3 serves KFAR, FFAR, KCAL, FCAL, KMEM, FMEM (line 515) and is absent from the KCAL and KMEM lists.
- "C1 to C7" names a C6 that does not exist.
- R-P and C5 are marked "all"; R-P is absent from the KCAL and KMEM lists, and C5 includes F500, so a failure of the
  printed-only F500 voids all staked rules.
Fix: write each rule's gate ids one by one from the table; R5d into KFAR and FFAR; D3 into KCAL, FCAL, KMEM, FMEM;
C5 split so that F500 voids only its printout.

**5. Gate D1's second made set cannot be built as written. BLOCKS.** Line 513. "X built the other way (P's costs on
IN, A's at mentions, `S_in = 0.1 + 0.05 e_s`, `S_far = 1`)": P's costs on IN give S_in = 0 exactly, not
0.1 + 0.05 e_s, and then the five d_s are identical. ST and OT costs of that X are not said, and A's cost on a
"neither" mention letter (208 MN letters) is not said in either D1 or D2.
Fix: "X costs on IN P's cost less (0.1 + 0.05 e_s) of P's minus A's; equals A elsewhere"; give A's neither-letter
cost.

**6. The denominator floor's arithmetic is wrong on one side, and the numerator has no error at all.** Lines 358-361
and 392-406. S = N/D with D at 4 se. D one se low gives 0.5 / 0.75 = 0.667, a move of 0.167; one se high gives 0.4, a
move of 0.10. "At most 0.125" is false; it is at most 0.167 (relative error of the share at most one third, not one
quarter). Also, the floor bounds the denominator only: KHALF and FHALF count `S_far ≥ 1/2` with no measure of the
window-sampling error of F_X, so a count near the edge is not told from noise.
Fix: correct the number; print the jackknife error of each S_far (the share formed again without each group) beside
the count. Non-blocking.

**7. R8c's tolerance is not defined in this text.** Line 524: `s` is not defined (BEATQ-1: the null draws' standard
deviation), `E|X − q|³` has no formula (BEATQ-1: q(1 − q)(q² + (1 − q)²)), and a bin with `v_k = 0` divides by zero.
Line 7 says the plan stands alone. Fix: copy the two definitions; drop bins with v_k = 0. Non-blocking.

**8. Training costs are missing.** Lines 596-598. "K's five ... takes minutes" and F's ten "at arm (f)'s cost on that
side" are not numbers. The plan puts F1500 at "the seconds of arm (a)" (line 231); arm (a) seed 1 trained in 5,230 s
on this machine and seed 9 in 3,232 s (logs above), so an F1500 training is about an hour or over it, and a run over
an hour goes to the lead before it is made. Fix: state both costs and flag F1500's five trainings for the lead.
Non-blocking.

**9. Two figures hold only for one case.** Line 78 and line 219: 20,296 numbers and 8,580 to 21,180 multiply-adds are
k = 30; the plan also allows k = 32 in mode 1, which is 17,728 numbers and 9,216 multiply-adds. Line 81 and 229:
arm (f)'s 1,228,800 is at 128 positions (385 symbols); on the 128 bytes it is scored on, REASON.md gives 1,130,880.
Fix: give both. Non-blocking.

**10. The F500 family count.** Line 611 (and the changes table): "staking both would make the family ten rules".
Adding F500 adds FFAR, FHALF and FCAL (no FMEM500, it has no T and H export): eleven rules, eight of them paired.
0.63 is the eight-paired figure and is right. Fix: "eleven rules, eight paired". Non-blocking.

**11. D5: "each exactly representable" is false** for 0.9, 0.1, 0.2, 0.3, 0.4, 0.45, 0.6, 0.7 (line 517). Only the
0.5 entries matter for the ≥ test, and the three counts 5, 0, 2 are right. Fix: "0.5 exactly". Non-blocking.

**12. Plants that do not reach what the gate serves.** Line 506: C4 serves all paired rules; its one plant (the bin
matching) can turn only the far rules red, so the identity floor of KCAL, FCAL, KMEM and FMEM has no planted fault.
BEATQ-1 had one a rule. Line 525: R8d's plant flips the sign of d_s and drops the null together; the flip alone makes
it read BETTER, so dropping the null is not tested. Fix: copy BEATQ-1's per-rule C4 plants; plant R8d's two faults
apart. Non-blocking.

**13. Section 0 is behind the machine.** Lines 133-141. `arm_b.s9.1500.bin` was written at 20:41:32 and the plan was
committed at 20:49:41; CIRISHolon's KD lane (`kd.rs`, `kproc.rs`) was banked at 20:41 (holes 2 and 3 come from it);
seed 1's two scores were printed at 20:04. Fix: restate at the mend, with what this review looked at. Non-blocking.

**14. A's export count.** Line 583: "BEATQ-1's costs for A's 20 exports". With seed 9, which the gates use, it is 24.
Non-blocking.

## Chances

Sums are right. One chance is not held up by what is on record: KMEM-VOID 0.10 (hole 2; near 1 as KD is written).
FMEM's chances were set for a held-out set that is not held out (hole 1). The mend restates both after the fix, and
says that no predictor's number was seen in doing so.
