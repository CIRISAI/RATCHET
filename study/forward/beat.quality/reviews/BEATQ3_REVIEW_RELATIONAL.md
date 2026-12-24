# BEATQ-3, review at step 4 (Attack): the relational lens

Plan read: `experiments/kindscope/PREREG_BEATQ3.md` at 58c6920c0a74b42ef286ead445ac536e5586be24, whole. Read beside
it: `experiments/kindscope/MISFITS.md` (whole), `experiments/kindscope/PREREG_BEATQ1.md` (sections 0, 3.1, 3.5, 8 and
the mend table), the issue `study/forward/beat.quality/issues/RATCHET_45.md` (the eight rows), CIRISHolon's
`engine/kernel/briefs/REASON.md` parts 4.2, 6.2 and 6.3 (branch claude/reason-tier-537, head 01307a278), RATCHET's
`PROCESS.md`. Checked on the machine at this review: `/home/user/runs/kd/` does not exist; the logs in
`/home/user/sched/logs/` are the ten the plan names plus none from KD or RF. No model file and no log of a run was
opened. Line numbers are the plan's.

Lens: the misfit registry, the three relational rows (section 4, lines 459 to 465) and the lessons table (section 8,
lines 558 to 573); shares with a denominator near zero; LEVEL answers a blind predictor reaches; numbers CIRISHolon has
printed; labels.

## Holes

**1. KFAR's LEVEL is what a predictor that learned nothing past one byte reads, and the plan calls it "keeps both
alike".** Where: lines 373 to 376 (the rule), 379 to 380 ("it reads alike on any predictor whatever its total bits"),
507 (C5), 617 to 619 (section 9, item 5), and the prereview table at lines 660 and 670 (hypothesis "keeps both
alike"). A K equal to the pair table P has `S_in = S_far = 0` on every seed, `d_s = 0`, `SE = 0`, and the `SE = 0`
branch returns KFAR-LEVEL. A K just under P reads shares near zero on both sides and LEVEL by `t`. C5 only asks for
bits under the byte table (4.4466), so a K that is the pair table and no more passes every gate. KD's own bar (REASON
6.3) is that the process is under the pair table by three standard errors; section 9, item 5 already says K may fail
it. So the LEVEL answer, at 0.25 for K and 0.55 (the expected answer) for F, is reachable by a blind predictor and does
not separate "keeps spelling and far context alike" from "keeps neither". Fix: add an answer `KFAR-NONE` (and
`FFAR-NONE`), checked after VOID and before the `t` rule, when the mean over seeds of `S_in` is under a bar set now
from no reading (for example `S_in` mean plus twice its SE under 0.1, one tenth of arm (a)'s gain), with its chance;
put P in the X slot as a made case that must read NONE (it now reads LEVEL by the `SE = 0` branch); strike "keeps
both alike" from the prereview hypotheses or tie it to the NONE split. Blocks the freeze.

**2. "Keeps both alike" is defined by no operation, and a uniformly weakened predictor is not LEVEL.** Where: lines
373 to 380 and gate R5d (line 518). The shares are ratios of bit differences. A predictor that is arm (a) degraded
the same way at every row, the mixture `λ A + (1 − λ) P` in probability, does not give equal shares, because `−log`
of a mixture moves a class by an amount set by how confident A is there. Arithmetic with round numbers (illustrative,
not read from any model): if A pays 1 bit inside words where P pays 2.5, and at a name pays 3 bits at the first
mention and 0.32 at the second where P pays 3.5 at both, then at `λ = 0.5` the mixture gives `S_in = 0.63` and
`S_far = 0.77`, `d_s = −0.14` on every seed. With five seeds and a small seed spread that reads FFAR-CARRIER or
KFAR-CARRIER for a predictor weakened alike everywhere. R5d mixes only the second-mention rows, so it never tests this.
The sentence at lines 379 to 380 is a claim, not a result. Fix: add a carried plant R5e on the exploring A's stride
file, the mixture at every row at `λ_s = 0.5 (1 + 0.25 e_s)`, and print what KFAR reads on it before the freeze (A's
seed 9 is the exploring pair, open to the instruments); if it does not read LEVEL, redefine the contrast so that it
does (shares formed on probabilities of the target, or the contrast read against the uniform-mixture reading as its
null), and state the null of "alike" as that operation. Blocks the freeze.

**3. "A calibrated predictor has E[Q] = 0 whatever its sharpness" is false as stated, and its "proved" label is
rounded up.** Where: line 95 to 96 (section 0, proved), line 430, line 480 to 481 (labels). The equality of
`E[ECE]` and the null's mean holds when the predictor's law is the outcome's law at every position. A predictor that
is calibrated in its bins but less refined than the truth (its bin mass at a position the conditional expectation of
the true bin mass given what it knows) has a smaller outcome variance per bin than its own null draws, `Σ π(1 − π) ≤
Σ q(1 − q)` because `Σ π² ≥ Σ q²` under coarsening, so `E[ECE] < N̄` and `E[Q] < 0`, more so the blurrier it is. K is
the blurriest predictor here. So KCAL-BETTER is reachable by a calibrated predictor with less refinement than arm
(a), with no better honesty about what it does not know. BEATQ-1's CAL carries the same sentence (its line 491 and
mend line 902); this bears on it too. Fix: restate section 0's identity with its premise (the predictor's law is the
outcome's law at each position); add a plant R8f: outcomes drawn from the exploring A's `score400` rows, and an X
made by averaging A's rows over random pairs of positions (calibrated by construction, less refined); print its `Q`
with its spread before the freeze; if `Q` sits below zero by more than the made seeds' SE, read KCAL one-sided (WORSE
against not WORSE) or rename BETTER to say what it also covers. Blocks the freeze.

**4. KFAR-SPELLER says the predictor "drops the far context"; the read is an observational saving, not a removal
(KS-PRICE-NOT-COST, not named in section 8).** Where: lines 373 to 375. `F` is a difference of bits between first and
second mentions; it says how much less a second mention costs, not what the predictor reads. The lead's word of
2026-12-24 asks for ablation as the method. Fix: word SPELLER as "saves less, as a share of arm (a)'s saving, at a
seen name than inside words"; add a printed ablation beside it: an export rule on a copy of the scoring text in which
each window's first mention is replaced by another name of the same length (the text's sha256 in the manifest), and
`F` read on it for every predictor; the drop in `F` is the realised use. Add KS-PRICE-NOT-COST to section 8. The
wording blocks the freeze; the ablation does not.

**5. FMEM's held-out set H holds bytes arm (f) trained on.** Where: lines 441 to 445, 452 to 453. H keeps a candidate
start when it lies at least 129 bytes from every drawn start. Arm (f) trains on 385 bytes from each drawn start
(REASON 6.2, arm (f)), so a held-out window starting 129 to 384 bytes after a drawn start is in F's training text.
On a grid of 129 that is about two candidates a draw, about 48,000 of 150,750 candidates before overlaps, so roughly a
quarter of H is training text for F and not for A. That lowers `M_F` against `M_A` and pushes FMEM toward LESS by
construction. Fix: for FMEM build H with the exclusion `h − d ≥ 385 or d − h ≥ 129` for every draw `d` (one H for both
X and A of a seed, so the pairing stays), state its count, and make gate R6a check it for F. Blocks the freeze for
FMEM.

**6. M-PLANT-OBS: the expected answers are absences on K, and no plant rides K's own files.** Where: line 518 (R5d),
line 521 (R6c), line 525 (R8d), line 562 (section 8). Every carried plant takes the exploring A's file as its base.
KFAR-SPELLER and KMEM-LESS, the expected answers for K, say K lacks something; the misfit's rule is that the pipeline
fires on a planted, known-carried difference on its own site first. The site is the X slot holding K's files, whose
rows sit near the pair table, with K's own noise. Fix: run R5d, R6c and R8d again with K's seed-9 export as the X base
(A's rows mixed into K's at second-mention rows for R5d; K's T rows sharpened for R6c), and the same for F1500's seed-9
export; the rule must return each side. Where K's seed-9 export does not exist at the freeze, the run does not start
until it does. Blocks the freeze (cheap: the same plants on another base).

**7. H-POWER: the "X equal to A" nulls return LEVEL through the `SE = 0` branch, not through real noise.** Where:
lines 518, 521, 525 (each plant's third case) and line 565. With X equal to A every `d_s` is exactly 0, so the null
never meets a seed spread. The misfit asks for a null at the real sample size. Fix: in the staked run, print the
rotated null for each paired rule, A of seed `s + 1` (mod 5) in the X slot against A of seed `s` (the five seeds'
real spread, no predictor read), and stake that it reads LEVEL as a gate; a rotated null that leaves LEVEL voids the
rule. On seed 9 alone this cannot be made; it is made in the staked run, gates first. Does not block the freeze if
written in before it.

**8. M-BASE-RATE-OMITTED on rows 6 and 8: the floor P is in the shares and missing from MEM and CAL.** Where: lines
424 to 425 (null codes 0, 2, 3, 4; no code for P), 436 to 437, 455 to 457, and C4 (line 506, P only in the share
rules). KMEM-LESS (expected, 0.55) is what any predictor with no capacity to hold a window reads; the pair table's own
gap is near zero. KCAL's floor predictors (P and the byte table) are near calibrated. Without their `M` and `Q`
printed, LESS and BETTER read as properties of K. Fix: give P and the byte table null codes (1 and 5), print their
`Q`, `N̄` and `M` beside every predictor, and print each `M` beside `b(H) − b_P(H)`, the gain over counting it is a gap
of. Does not block.

**9. G-SECOND-READ across the two plans.** Where: lines 235 to 236, 530 to 532, 582 to 583, 570. A's seeds 1 to 5
files are BEATQ-1's; BEATQ-1's staked run reads them and prints `F_A`, `Q_A`, `M_A` and A's class bits. If BEATQ-1
runs first, every denominator and floor test of BEATQ-3 (which read A and P alone) is known before BEATQ-3's staked
read, and the reads log counts only this plan's opens. Fix: state that both plans are frozen before either staked
run; log reads of A's files to one shared file across both plans; say in section 0 which of A's numbers BEATQ-1 will
have printed by BEATQ-3's run. Does not block if stated.

**10. The mend may see KD's seed-9 totals; the plan does not lock its chances and expected answers against them.**
Where: lines 67 to 73, 140 to 141, 224 to 225. The mend writes in K's shape after KD prints its eight cells. Lines 67
to 68 leave the chances and expected answers open to the mend. A total bits figure for K near or over the pair table
moves the chance of item 1's LEVEL and of every K answer. Fix: one sentence: the chances and expected answers are
those of commit 58c6920c and the mend changes none of them after any KD or RF number is printed; any change goes to the
research lead with the number seen. Does not block if added.

**11. Section 4, the joint row, says "each rule reads one quantity"; KFAR and FFAR read a contrast of two.** Where:
line 465. `d_s = S_in − S_far` joins the spelling share and the far share of one predictor; that is the joint of two
reads, measured. Fix: say so in the row: KFAR measures the joint of the two shares of one predictor as their
difference; no joint across rows or plans is read. Does not block.

**12. M-TAG-AS-PROPERTY: the label-shuffle null of `F` is printed and gates nothing.** Where: lines 384 to 387 and
566. A floor at 4 jackknife standard errors (line 355) says `D_far` is not window noise; it does not say the saving
comes from the earlier mention rather than from where second mentions sit (after "said", in later sentences). The
shuffle null's expected value is not derived either (KS-NULL-EXPECTATION). Fix: add to the floor condition, which
reads A alone, that `F_A(s)` exceeds the 95th percentile of its own label-shuffle null on every seed; derive the
shuffle null's expected value (or simulate it on a made file whose first and second mentions cost alike) before it is
staked. Does not block.

**13. The position effect inside a bin is not "the same for every predictor".** Where: lines 330 to 332. The offset
of 0.26 to 2.19 indices is the same text for every predictor, and its effect on bits is not: P has none, A gains with
context. So a predictor that improves with position alone earns `S_far`. Small at 16-index bins, and stated. Fix:
word it "the same offset in every predictor's text; its cost differs by predictor and is zero for P", and print `F`
with eight-index bins beside it. Does not block.

## Misfits checked and found stopped

- M-ONE-MODEL-DELTA (line 564): every answer is against arm (a), with P only scaling. Stopped.
- M-FLOOR-UNSTAKED (line 567): C4 gives the identity floor for every paired rule. Stopped for the shares; see hole 7
  for the noise floor.
- KS-NULL-EXPECTATION for KCAL's null: `E0` derived with Goldstein's bound in R8c. Stopped; the shuffle null of `F` is
  hole 12.
- Shares near zero: `D_in` is the pair table's gain inside words; `D_far = F_A − F_P` with `F_P` near zero by
  construction (a pair table pays the same at first and second mentions except at the first letter). The jackknife
  floor at 4 se on A and P alone (lines 350 to 365) and gate D4 stop a near-zero denominator. Stopped.
- Numbers CIRISHolon printed: the kernel speeds (47,892 and the others, REASON 6.3) are cited as CIRISHolon's; F2 seed
  1 (1.6291, 1.6760) is cited as looked at; KD and RF have printed nothing at this review (`/home/user/runs/kd/`
  absent, no KD or RF log); the plan says KD's totals will be looked at. No printed number is read as unseen. Hole 10
  covers what the mend sees.
- Arithmetic checked: `P(|t| > 2)` at 4 degrees is 0.1161; `1 − 0.8839^6 = 0.52`; `6 × 0.1161 = 0.70`; 6/32 and
  20/32; the normal tail beyond 4 is 3.17e-5; D1's `t = 0.9 / 0.017678 = 50.9`; D2's `0.1 / 0.0070711 = 14.14`.

## Labels

- Line 95 to 96 and 430 and 480 to 481: "proved" for the calibration identity without its premise. Rounded up (hole
  3).
- Lines 373 to 375: "drops the far context" for an observational saving. Rounded up (hole 4).
- Lines 379 to 380: "reads alike on any predictor whatever its total bits" stated as fact; it is a claim the plan has
  not tested and hole 2 gives arithmetic against it.
- Every other label (measured with its domain at lines 469 to 475, the jackknife floor as a wager at lines 485 to 487,
  the power table measured on a made model) is as strong as its record and no stronger.

## Verdict

Fix first. Holes 1, 2, 3, 4 (its wording), 5 and 6 block the freeze; each fix is a named plant, a named answer or a
sentence, and none needs a model of seeds 1 to 5 opened. Holes 7 to 13 are written in during the same mend.
