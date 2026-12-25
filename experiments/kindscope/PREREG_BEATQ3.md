# BEATQ-3: does a fast predictor keep what makes a text follow, or only its spelling (issue 45, rows 5, 6 and 8, on the fast predictors). FROZEN 2026-12-25 on the research lead's word (the text is mend 6)

DRAFT, not frozen. Committed alone, before any code (`PROCESS.md`, a registration's life, step 1). Written from
`study/templates/PREREG_TEMPLATE.md`, in the form of `experiments/kindscope/PREREG_BEATQ1.md` (BEATQ-1, DRAFT, read at
its mend 2, commit 3d6053d on branch plan/beatq1). BEATQ-3 uses BEATQ-1's classes, mentions, cells, windows, the
quantity `F`, the memorisation gap `M` and the calibration quantity, on other files. Every definition this plan uses is
copied into its own text below, so the plan stands alone if BEATQ-1 changes before either is frozen. Where this text
and BEATQ-1's differ, this text governs BEATQ-3.

```
task: issue #45, rows 5, 6 and 8, on the fast predictors
experiment: kindscope.beatq3
status: FROZEN 2026-12-25 on the research lead's word ("Yes proceed", to the question whether to freeze BEATQ-1 and BEATQ-3 as written); the text is mend 6, read "freeze" by the independent reader of mend 6 (study/forward/beat.quality/reviews/BEATQ3_READ_6.md)
rule.KFAR.answers: KFAR-INSIDE | KFAR-LEVEL | KFAR-FAR | KFAR-NONE | KFAR-VOID
rule.FFAR.answers: FFAR-INSIDE | FFAR-LEVEL | FFAR-FAR | FFAR-NONE | FFAR-VOID
rule.KHALF.answers: KHALF-MOST | KHALF-SPLIT | KHALF-LESS | KHALF-VOID
rule.FHALF.answers: FHALF-MOST | FHALF-SPLIT | FHALF-LESS | FHALF-VOID
rule.KIN.answers: KIN-MOST | KIN-SPLIT | KIN-LESS | KIN-VOID
rule.FIN.answers: FIN-MOST | FIN-SPLIT | FIN-LESS | FIN-VOID
rule.KCAL.answers: KCAL-OVER | KCAL-LEVEL | KCAL-UNDER | KCAL-VOID
rule.FCAL.answers: FCAL-OVER | FCAL-LEVEL | FCAL-UNDER | FCAL-VOID
rule.KMEM.answers: KMEM-MORE | KMEM-LEVEL | KMEM-LESS | KMEM-VOID
rule.FMEM.answers: FMEM-MORE | FMEM-LEVEL | FMEM-LESS | FMEM-VOID
expected: KFAR-INSIDE; FFAR-LEVEL; KHALF-LESS; FHALF-MOST; KIN-LESS; FIN-MOST; KCAL-LEVEL; FCAL-LEVEL; KMEM-LESS; FMEM-LEVEL
chance.KFAR-INSIDE: 0.55
chance.KFAR-LEVEL: 0.20
chance.KFAR-FAR: 0.10
chance.KFAR-NONE: 0.05
chance.KFAR-VOID: 0.10
chance.FFAR-INSIDE: 0.25
chance.FFAR-LEVEL: 0.53
chance.FFAR-FAR: 0.15
chance.FFAR-NONE: 0.02
chance.FFAR-VOID: 0.05
chance.KHALF-MOST: 0.05
chance.KHALF-SPLIT: 0.10
chance.KHALF-LESS: 0.75
chance.KHALF-VOID: 0.10
chance.FHALF-MOST: 0.60
chance.FHALF-SPLIT: 0.15
chance.FHALF-LESS: 0.20
chance.FHALF-VOID: 0.05
chance.KIN-MOST: 0.35
chance.KIN-SPLIT: 0.15
chance.KIN-LESS: 0.40
chance.KIN-VOID: 0.10
chance.FIN-MOST: 0.80
chance.FIN-SPLIT: 0.07
chance.FIN-LESS: 0.08
chance.FIN-VOID: 0.05
chance.KCAL-OVER: 0.30
chance.KCAL-LEVEL: 0.35
chance.KCAL-UNDER: 0.25
chance.KCAL-VOID: 0.10
chance.FCAL-OVER: 0.20
chance.FCAL-LEVEL: 0.55
chance.FCAL-UNDER: 0.20
chance.FCAL-VOID: 0.05
chance.KMEM-MORE: 0.05
chance.KMEM-LEVEL: 0.30
chance.KMEM-LESS: 0.55
chance.KMEM-VOID: 0.10
chance.FMEM-MORE: 0.20
chance.FMEM-LEVEL: 0.60
chance.FMEM-LESS: 0.15
chance.FMEM-VOID: 0.05
runs: 5 seeds of each of K (the kernel's process alone, tables by descent, at the one cell of KD named in section 2) and F (arm (f), 1,500 steps), each paired by seed with arm (a) at 1,500 steps; F at 500 steps, the byte-pair floor P, the byte table, A16 and the swap ablation printed; the exploring seed 9 for the gates only
rerun: bash experiments/kindscope/beatq3_exports.sh && python3 experiments/kindscope/beatq3.py --exports /home/user/runs/beatq3 --a-exports /home/user/runs/beatq1 --seeds 1,2,3,4,5 --out experiments/kindscope/beatq3_result.json
frozen at: 2026-12-25 04:36 UTC, by the commit that carries this line; its parent, 971b9545dd55a01351bbefb7eb102b6ee0188daf, holds the ledger made again before the freeze was asked
```

A red gate means no rule it serves is read. That rule's answer is then its `-VOID` word, recorded as
`rule.NAME: NAME-VOID` with the gate's id and the number that failed (table 6.1 maps gates to rules). In every rule
the `-VOID` condition is checked first, and the other answers are read only when it does not hold. A rule's `-VOID`
condition also holds when any value it reads (a class mean, `F`, a share, a denominator or its standard error, `d_s`,
`m`, `SE`, `t`, `M`, `Q`, a null's mean) is not a finite number, and when a share's denominator is under its floor
(section 3.2).

**What is fixed by this text, and when.** The predictors, quantities, classes, floors, bars, chances and expected
answers are those of this text and of the research lead's rulings on section 9's items, taken before the freeze. The
chances and expected answers are those of draft 1 (commit 58c6920c), carried unchanged and moved only where mend 1
added an answer or a rule (section "Mend 1" says which). Two were carried across a changed contrast: KFAR-INSIDE (0.55)
and FFAR-INSIDE (0.25) are draft 1's SPELLER chances, written for the sign of `S_in − S_far` and carried unchanged to
the matched-mixture contrast of section 3.3, not estimated again for it; the same holds for the LEVEL and FAR chances
of those two rules. No total of the KD or RF lanes had been printed when the chances were written (20:49:41 UTC) or
moved (21:22:55 UTC): the first file of those lanes on the ledger, /home/user/runs/kd/pair.txt, was written at
21:28:33 (section 0, "The ledger"). Mends 2 to 5 looked at totals printed after that (section 0 names those each mend
opened; the ledger lists every file, opened or not), and none of them moved a chance or an expected answer. Any later
change to a chance or an expected answer goes to the research lead with the number seen. One item was to be named by
CIRISHolon's side before the freeze and written into this text before the freeze: the cell of the process K (mode,
`k`, `p_K`, `n`, rate, steps), chosen by the rule of section 2 from KD's eight cells on the exploring seed 9. Mend 5
named it from KD's held-out file (section 2). The instruments of this plan are built after the freeze, so no
instrument of this plan prints a class split of any predictor before then. What the instruments print on the
exploring seed when they are built is listed in the results as looked at before the staked read. A change after the
freeze is an amendment and names the value seen.

## 0. What is on record, read first

**Why this plan.** The research lead's goal of 2026-12-24 is high speed reasoning on a mobile device (the context
file's last section; CIRISHolon's brief REASON.md part 6.3, read only). CIRISHolon is building predictors a phone can
run: the kernel's own process, 20,296 numbers at `k` = 30 in mode 0, 8,580 to 21,180 multiply-adds a byte (`n` = 1 to
15) against arm (a)'s 3,588,096, with its tables trained by descent on stories (CIRISHolon's line KD; at `k` = 32 in
mode 1 KD's own line prints 17,728 numbers and 9,216 multiply-adds a byte, written into section 2 with the cell); and arm (f), a byte a frame, 1,228,800 multiply-adds at 128
positions and 1,130,880 on the 128 scored bytes, a third of arm (a)'s (CIRISHolon's line RF). Bits a character alone do not say whether such a
predictor reasons: a predictor that spells well and forgets who the story is about can score close to one that does
not. Issue 45 asks how to judge reasoning quality. BEATQ-3 points three of RATCHET's reads at the predictors that will
run on the phone: far context (row 5), memorisation (row 6) and calibration (row 8).

**Proved, and so not staked.**
- The share kept is an affine map of a predictor's bits: `S_c(X) = (P_c − X_c) / (P_c − A_c)` gives `S_c(A) = 1` and
  `S_c(P) = 0` for every class whose denominator is not zero. This is an identity; gate C4 holds the instrument to it.
- Bits a character is the logarithmic score, a strictly proper score (Good 1952; Gneiting and Raftery 2007). Its mean
  splits into a calibration term and a refinement term (DeGroot and Fienberg 1983), so a predictor with more bits is
  not thereby worse calibrated, and row 8 reads the calibration side alone.
- The sum over bins of `Σp − Σy` is zero at every position once each row is divided by its own sum (one outcome,
  probabilities summing to one), so a calibration error over all 256 outcomes in one bin is zero for every predictor;
  the bins carry the whole reading.
- When each position's outcome is drawn from the predictor's own row, the expected value of its calibration error
  equals that of its own sampling null exactly, so row 8 stakes the error less the null's mean. The premise is that
  law, not calibration in the bins: a predictor calibrated in the bins and less refined than the outcome's law (each
  row an average of the rows the outcomes follow) has a null of larger variance in every bin (`Σ m(1 − m) ≥
  Σ q(1 − q)` by concavity, `m` the averaged probability, `q` the outcomes' own), so its expected error sits under its
  null's and `Q < 0`. Row 8's answers are named for the side of the floor (OVER, UNDER), not for better or worse
  calibration, and gate R8f shows the blurred predictor reading under its floor (section 3.5).
- For a sum `S` of independent centred terms with variance `v`, `|E|S| − sqrt(2 v / π)| ≤ Σ E|X_i|³ / v` (Goldstein,
  Annals of Probability 38, 2010). Gate R8c's tolerance uses it.
- The process K is linear in its chart between reads: one sub-step is `c ← b[j] + E[v] (first sub-step only) + A[j] c`,
  and its read-out is `w0 + W c` before the softmax (REASON.md part 4.2, R4 and R6). KD's argument `--P` is 5 in
  its mode-0 shapes and 1 in mode 1 (the one map REASON.md's row KD names); it is written `p_K` here so that it is not
  confused with the floor P. What it can hold of a name 100
  bytes back is what a 30-number linear state carries through 100 to 1,500 sub-steps. Nothing here proves it holds
  none; the reading measures it.
- A counted table of `c` bytes (CIRISHolon's line KN, holon-reason-train's ntable.rs at lane/kn 90236eef2) gives at each place a
  distribution that is a function of the `min(c, j)` bytes of the window before index `j` alone:
  `p_l(x | s) = (n(s, x) + u(s) p_{l−1}(x | s′)) / (n(s) + u(s))`, `p_{−1} = 1/256`, a context never counted passing
  `p_{l−1}` on, counted on training windows from place 1 with contexts inside the window (Cleary and Witten 1984;
  Witten and Bell 1991); `n(s, x)` is the count of byte `x` after context `s`, `n(s)` is the sum of `n(s, x)` over
  `x`, and `u(s)` is the count of different bytes counted after `s` (the bytes `x` with `n(s, x) ≥ 1`). So it carries nothing from more than `c` bytes back, and every (context, byte) of a window
  it counted has `n(s, x) ≥ 1`. Gates T5-FAR and T5-MEM (section 6) read these two facts on a real table.

**Measured, and on which domain.**
- ORIGIN-1 (`experiments/kindscope/PREREG_ORIGIN1.md`) is VOID as frozen: its gradient gate fired
  (`experiments/kindscope/origin_result.json`). This plan cites no ORIGIN-1 value in any rule.
- F2 seed 1 on the lead's first machine: (a) 1.6291 and (b) 1.6760 bits a character (issue 45, line 25). Measured
  there, one seed, read as scores only.
- CIRISHolon's kernel column (REASON.md part 6.3): `kernel_rsn.wasm` (sha256 e791058e…0317ec) reads 63,556 bytes a
  second at `n` = 15, 131,905 at `n` = 5 and 156,722 at `n` = 1 on one core of this machine, `r_logits` and `r_step`
  only; with the host's softmax and the bits of each byte, 47,892, 108,911 and 112,486. Tables drawn, not trained: no
  bits are read from them. Section 9's costs use the slowest, 47,892 bytes a second.
- The texts, counted by this plan and by BEATQ-1 (below). No model was run for this plan.

**Who got there first, by name.**
- CIRISHolon's D1 and M6 lines (REASON.md parts 6.2 and 6.3) for the share kept, `S = (P − D) / (P − R)` and
  `S(H) = (P − B(H)) / (P − M)`, and for the edge of one half "between most and less than most of what descent on
  stories adds over counting". This plan uses both word for word, on its own classes.
- RATCHET's BEATQ-1 for the classes, names, mentions, cells, `F`, `M` and the calibration quantity, copied below.
- CIRISHolon's part 6.2 for the terms of a paired difference (`d_s`, its deviation over `n − 1`, its standard error,
  one side or level at twice it).
- Naeini, Cooper and Hauskrecht (AAAI 2015) for the expected calibration error over bins; Guo, Pleiss, Sun and
  Weinberger (ICML 2017) for its top-choice form; Kull and co-authors (NeurIPS 2019) for the form over every class.
- Quenouille (1949) and Tukey (1958) for the jackknife, used here for each share's denominator.
- Shannon (1951, "Prediction and entropy of printed English") for reading a predictor's bits by how much context it
  uses; the class split of bits by distance is his question at byte scale.

**Looked at before this plan, exactly.**
- The context file's list: seed 1 on the lead's first machine, 1.6291 for (a) and 1.6760 for (b); on this machine seed
  1 of (a) and (b) was trained again (REASON.md part 6.2, "F2 on a second machine") and its two scores were printed at
  20:04 UTC (below). Seeds 1 to 5 of every arm on this machine are read for their scores alone until the research lead
  freezes RATCHET's plans; no instrument of this side opens their states before then.
- The exploring pair, arms (a) and (b) on seed 9. Draft 1 (written 20:40 UTC, committed 20:49) said that
  arm_b.s9.1500.bin did not exist; it was written at 20:41, before that commit. Both weights files are now in
  /home/user/runs/explore/ (arm_a.s9.1500.bin written 19:50, arm_b.s9.1500.bin 20:41).
- **Looked at by the reviewers and by mend 1 (2026-12-24, 21:10 UTC), the totals only.** The BARS reviewer read the
  tails of the scheduler's logs and saw 1.6291, 1.6760, 1.6379 and 1.6734. Mend 1 read the last four lines of x9-a.log,
  x9-b.log, f2-a-s1.log, f2-b-s1.log and f2-a-s2.log in /home/user/sched/logs/: arm (a) seed 9 1.6379 and arm (b)
  seed 9 1.6734 bits a character on the scoring text; seed 1 on this machine 1.6291 for (a) and 1.6760 for (b), the
  same four decimals as the lead's first machine; training seconds 3,231.9 (a s9), 2,863.5 (b s9), 5,229.7 (a s1) and
  5,236.5 (b s1); f2-a-s2.log's running bits on its training windows at steps 1,300 to 1,375 (1.677 to 1.781 bits a
  byte, a training line, not a score). Seed 1's two scores were printed at 20:04. These are totals; none is a class
  split, a share, `F`, `M` or `Q`.
- CIRISHolon's KD lane: its working tree was banked at 20:41 (CIRISHolon commit 8beefff31, kd.rs and kproc.rs).
  Mend 1 read kd.rs there and in CIRISHolon's KD worktree, and the run script /home/user/runs/kd/runs.sh (written
  21:09): four shapes, (mode 0, `k` 30, `p_K` 5, `n` 1, 5, 15) and (mode 1, `k` 32, `p_K` 1, `n` 1); a rate sweep for
  each over 3e-3, 1e-2, 3e-2 and 1e-1 at 300 steps on seed 9, chosen by bits on 400 windows of TinyStories-valid that
  training does not draw (stream key "kd held out"); each shape trained at its rate for 1,500 and 6,000 steps and
  scored on the 400 scoring windows. At 21:10 UTC /home/user/runs/kd/ holds runs.sh alone: no pair line, no sweep, no
  training log and no score of the process K had been printed, and none was looked at; at 21:10 arm (f) had no log.
  Every text file the KD and RF lanes, and every other lane, write under /home/user/runs before the freeze is on the
  ledger (below, "The ledger") and is treated as seen; the entries below name the files each mend opened.
  **The total bits are looked at; the class split is not**: no file of log-probabilities of
  any predictor was opened for this plan, and no class split of any predictor, the floor P included, was computed.
  The share and the class split of every predictor are first printed by the instrument after the freeze.
- **Looked at by mend 2 (2026-12-24, 21:38 UTC), KD's first totals, all on seed 9.** In /home/user/runs/kd/:
  pair.txt (sha256 5030fea8…5eb78): on the 400 scoring windows the byte table reads 4.4613 and the pair table
  3.3096 bits a character. The four sweeps at 300 steps, bits on KD's 400 held-out windows of TinyStories-valid at
  rates 3e-3, 1e-2, 3e-2, 1e-1: mode 0 `n` = 1 (sweep_m0_k30_P5_n1.txt, 1f3f8840…09625) 4.2514, 3.2367, 2.9227,
  2.8511, rate 1e-1 chosen; mode 0 `n` = 5 (sweep_m0_k30_P5_n5.txt, f3312254…7644c) 3.7367, 3.0690, 2.9337, 3.0694,
  rate 3e-2 chosen; mode 0 `n` = 15 (sweep_m0_k30_P5_n15.txt, 39486e8f…cb2cb) 3.8511, 3.2577, 3.3178, NaN, rate
  1e-2 chosen; mode 1 `k` = 32 (sweep_m1_k32_P1_n1.txt, ef6fd42e…eb7) 4.1110, 3.1240, 2.8338, 2.7485, rate 1e-1
  chosen. One cell scored: mode 0, `k` = 30, `p_K` = 5, `n` = 1, rate 1e-1, 1,500 steps
  (score_m0_k30_P5_n1.1500.txt, e4fdea8a…3aaf0; tables sha256 cd369021…e7d82), 2.7733 bits a character on the 400 scoring windows, 20,296 numbers, 8,580
  multiply-adds a byte, the pair table less the process +0.5362 bits with standard error 0.0086 a window; trained in
  42.4 s (train_m0_k30_P5_n1.1500.log). These are totals. None is a class split, a share, `F`, `M` or `Q`, and no
  chance or expected answer was moved after they were seen. The other seven cells and the eight held-out scores of
  section 2's rule had not been printed at 21:38.
- **Looked at by mend 3 (2026-12-24, 22:11 to 22:45 UTC), the totals printed since mend 2 listed here, each with its
  file; the list left out four files written before mend 3's commit (22:45:38), named in mend 4's entry below.** All
  are totals on seed 9 unless named; none is a class split, a share, `F`, `M` or `Q` of a staked predictor, and no
  chance or expected answer was moved after they were seen. In /home/user/runs/kd/, each on the 400 scoring windows by
  KD's twin: mode 0 `k` 30 `n` 5 rate 3e-2 at 1,500 steps 2.8688, 12,180 multiply-adds a byte
  (score_m0_k30_P5_n5.1500.txt, 3dda8263…8d12d); `n` 15 rate 1e-2 at 1,500 steps 2.9508, 21,180
  (score_m0_k30_P5_n15.1500.txt, d56c6747…6b546); mode 1 `k` 32 `n` 1 rate 1e-1 at 1,500 steps 2.7242, 17,728 numbers,
  9,216 multiply-adds a byte (score_m1_k32_P1_n1.1500.txt, 75c35675…8a727); mode 0 `n` 1 at 6,000 steps 2.7478
  (score_m0_k30_P5_n1.6000.txt, 12d052dc…4024c); mode 0 `n` 5 at 6,000 steps 2.8382 (score_m0_k30_P5_n5.6000.txt,
  fda428e7…fa705, written 22:09). The names of KD's tables files and training logs were listed; the logs were not
  opened. CIRISHolon's line KN (/home/user/runs/kn/score.txt, 4caa4ae4…41513): counted tables at 0 to 8 bytes of
  context on the 400 scoring windows, counted on the first 3,072,000 bytes of TinyStories-valid 4.4619, 3.3107, 2.4482,
  1.8838, 1.6231, 1.5121, 1.4735, 1.4842, 1.5253; counted on the 24,000 windows arm (a) draws at seed 9 4.4614, 3.3094,
  2.4463, 1.8805, 1.6195, 1.5124, 1.4794, 1.4954, 1.5431; counted on the whole file 4.4613, 3.3090, 2.4428, 1.8689,
  1.5855, 1.4402, 1.3591, 1.3237, 1.3194; arm (a) seed 9 1.6379 beside them. Line KP (/home/user/runs/kn/place.txt,
  ae78c19f…1f9b): mean bits in places 1 to 8, 9 to 32, 33 to 64, 65 to 128 of arms (a) and (b) at seed 9 and of the 3-
  and 5-byte tables (arm (a) 2.1069, 1.6332, 1.6104, 1.5948; arm (b) 2.1344, 1.6720, 1.6413, 1.6324; 3-byte 2.1111,
  1.8683, 1.8788, 1.8638; 5-byte 1.8962, 1.4753, 1.5040, 1.4820), `G(a) − G(5-byte)` 0.0451 with standard error 0.0187.
  F2 on five seeds of this machine (the logs /home/user/runs/f2/worker-logs/f2-{a,b}-s{1..5}.log, read through the
  context file's list): arm (a) 1.6291, 1.6245, 1.6221, 1.6259, 1.6486; arm (b) 1.6760, 1.6729, 1.6158, 1.6563, 1.6717;
  these are scores of seeds 1 to 5 and no state of those seeds was opened. Arm (f) seed 9 at 500 steps 1.8376
  (/home/user/sched/logs/x9-f-500.log, 9d99c096…4ec); the last three lines of x9-f-1500.log, running training bits at
  steps 975 to 1,025 (1.620 to 1.652 bits a byte, training lines, not a score). Mend 3's own computations, on made
  inputs, on texts, and on seed 9's counted table: the swap builder run again (its counts and both sha256 reproduce);
  the made data of gates C4, D2, D4, T5-FAR and T5-MEM (section 6, each with its numbers there); and, for T5-MEM, the
  5-byte table counted on arm (a)'s 24,000 seed-9 draws read on those draws and on 24,000 held-out windows of
  TinyStories-valid built against arm (a)'s seed-9 draws alone (`M` 0.1777, `O` 0.1543, `se_D` 0.0027; its score on
  the 400 scoring windows, 1.5124, reproduces KN's printed total). That table is a gate's predictor, not a staked one.
- **Looked at by mend 4 (2026-12-24, 23:03 to 23:32 UTC), the totals mend 3's list left out, each with its file and
  sha256.** File times show each was written before mend 3's commit (22:45:38). All are totals on seed 9; none is a
  class split, a share, `F`, `M` or `Q` of a staked predictor, and no chance or expected answer was moved after they
  were seen. KD's last two cells, each on the 400 scoring windows by KD's twin: mode 0 `k` 30 `p_K` 5 `n` 15 rate 1e-2
  at 6,000 steps 2.9270, 20,296 numbers, 21,180 multiply-adds a byte, the pair table less the process +0.3826 with
  standard error 0.0065 a window (score_m0_k30_P5_n15.6000.txt, written 22:18:59, sha256
  436abb78c5f4e1f3c369eeb344004f4876fbf3ba0156a628c259d501a77200b4); mode 1 `k` 32 `p_K` 1 `n` 1 rate 1e-1 at 6,000
  steps 2.7107, 17,728 numbers, 9,216 multiply-adds a byte, the pair table less the process +0.5989 with standard
  error 0.0095 (score_m1_k32_P1_n1.6000.txt, written 22:26:16, sha256
  532cf179c63dff8f8b5c51177126fff13acc3d054620c90d1a268f39496c1efa). So KD had printed all eight cells' scores on the
  scoring windows by 22:26, not six: 2.7733, 2.8688, 2.9508 and 2.7242 at 1,500 steps and 2.7478, 2.8382, 2.9270 and
  2.7107 at 6,000 (mode 0 `n` 1, 5, 15; mode 1). Arm (f) at 1,500 steps: its run had ended at 22:23
  (/home/user/sched/logs/x9-f-1500.log, last written 22:23:43, sha256
  7997351a188746fd013986d91431aad8d2294afa49f92beece3382e22bda5b4b; weights /home/user/runs/explore/arm_f.s9.1500.bin,
  written 22:23:34, sha256 17eeaafa5bbab2c3fd3d804fb6b510400cf6410ebe99a7d7553681ade63051db, not opened): the log's
  last lines read "trained 1500 steps in 2430.6 s: 1.620 s a step", group scales 0.21674, 0.22541, 0.20614, and
  "F2 arm f s9 step 1500: 1.5379 bits a character on ORIGIN-1's scoring text", against arm (a) seed 9's 1.6379 on the
  same windows. CIRISHolon's line KN: /home/user/runs/kn/pursuit.txt (written 22:16:54, sha256
  98a6b65fa6641bfc5c4977fb4a3a1babd3b993de2a0d0725994a6e30b62c7aed), tables at 5 to 8 bytes counted on the whole of
  TinyStories-valid and cut to the bytes of arm (a)'s weights file (4,400,248) and arm (b)'s (12,804,360), on the 400
  scoring windows, uncut 1.4402, 1.3591, 1.3237, 1.3194 at 5 to 8 bytes; cut by whole contexts to 4.4 MB 1.4409,
  1.3767, 1.3723, 1.3824 and to 12.8 MB 1.4402, 1.3587, 1.3207, 1.3096; cut by entries to 4.4 MB 1.4610, 1.6680,
  2.1454, 2.7054 and to 12.8 MB 1.4402, 1.3762, 1.5071, 1.8299; arm (a) seed 9 less the 7-byte table cut by contexts
  to 4.4 MB +0.2656 with standard error 0.0069 over 20 groups (the file's own `se`). /home/user/runs/kn/pack.txt
  (written 22:06:00, sha256 a4776d42ca638956f5e9ecc14661018c111753f8664e15eeec5354eb136d6ebc): the 3- and 5-byte
  tables counted on the first 3,072,000 bytes packed to 239,576 and 3,056,704 bytes, read back from the file alone at
  1.883846777 and 1.512135718 bits, 400 of 400 window means equal to the table in memory bit for bit.
  /home/user/runs/kn/speed.txt (written 22:09:29, sha256
  2fb6d1b67752599ba72ded0918a65ebdeb100c97130d9b7e94ea03350e367abb): native speed on one core of this machine beside
  three trainings, medians of five readings, 3-byte table 5,620,214 bytes a second for one byte's probability and
  952,110 for the whole distribution, 5-byte table 1,840,666 and 599,687; stream bits 1.8484 and 1.4657 a byte. KD's
  windows file score_windows.u8 (22:26) holds windows, not a total, and was not opened.
- **Opened by mend 5 (2026-12-25, 00:00 to 00:30 UTC), all on the exploring seed 9 or totals.** KD's held-out file
  /home/user/runs/kd/heldout_6000.txt (written 2026-12-24 23:51:47 UTC by CIRISHolon's lane/kg at commit
  996ebaac26e36cd02b7761cf5b033127aaa57f1f, `kg kd-heldout`; sha256
  ae56a6be540a7b73511d6527db45647cd14dc494d5fbf5b694eac629fd5db3a3), opened at this mend: on 400 windows of
  TinyStories-valid drawn by KD's sweep rule (stream (9, "kd held out")), each sharing no byte with the 96,000 windows
  of 6,000 steps of seed 9's stream (9, "kd windows"), the eight seed-9 cells read 2.763290475 (mode 0 `n` 1, 1,500
  steps), 2.736471957 (mode 0 `n` 1, 6,000), 2.949705226 (mode 0 `n` 15, 1,500), 2.922177230 (mode 0 `n` 15, 6,000),
  2.860422920 (mode 0 `n` 5, 1,500), 2.830915709 (mode 0 `n` 5, 6,000), 2.714618883 (mode 1, 1,500) and 2.701975402
  (mode 1, 6,000) bits a character; section 2's rule names K's cell from them. KD's training log of that cell,
  train_m1_k32_P1_n1.6000.log (written 22:24:11, sha256 e9ca3c267cbc4ab2b5964b5616e0d409eabd2aa7a9eeec2418e805c57cf8ebe3),
  read for its first line and its four lines "trained steps": 45.8, 40.4, 38.4 and 43.0 s for steps 0 to 1,500, 1,500
  to 3,000, 3,000 to 4,500 and 4,500 to 6,000 (167.6 s). The arm (f) rows of /home/user/runs/f2/scores.tsv (last
  written 23:54:30, sha256 d3c3d3be1daae30c147892675169e45d864c990d0e7fcdd11a3a40692103c0e5): seed 9 at 500 steps
  1.8376 and at 1,500 steps 1.5379 (named above), and the staked seeds' totals, at 1,500 steps seed 1 1.5517, seed 2
  1.5483, seed 3 1.5546, seed 4 1.5394, and at 500 steps seed 1 1.8408; these are scores of seeds 1 to 4 and no state of
  those seeds was opened. KG's two score files /home/user/runs/kg/score_r8.txt (23:36:16) and score_r16.txt (23:52:49):
  the process with its map chosen by the byte, seed 9, 1,500 steps, 2.3694 (20,288 numbers, 9,736 multiply-adds a byte)
  and 2.2098 (22,848 numbers, 10,256) on the 400 scoring windows. /home/user/runs/km/export.txt (23:23:01): it names
  arm (a) seed 9's `score400` and held-out log-probability files written for line KM (mean bits 1.637913350 and
  1.638567138); those files are of the exploring seed and were not opened. None of these is a class split, a share,
  `F`, `M` or `Q` of a staked predictor, and no chance or expected answer was moved after they were seen.
- **The ledger.** `study/forward/beat.quality/SEEN_LEDGER.md` lists every text file under /home/user/runs, where
  CIRISHolon's side writes, with its last write (UTC), bytes, sha256 and the first line in it that states a total. It
  was made at 2026-12-25 00:01:33 UTC by `python3 -I /home/user/briefs/tools/seen_ledger.py` (189 files) and
  committed alone (763a2b681accdccec3ed9edae5791a8839b424db). This plan's writers treat every file it lists as seen,
  whether or not a writer opened it. The files of every committed ledger are seen together: a file listed by one
  ledger and deleted before the next (as /home/user/runs/kr/repro0.txt, kr/reproduce_after.txt and kw/check.txt,
  on the ledger of 00:01:33 and gone by 00:25:44) stays on the record in the commit that listed it. That covers the two KD-lane rate sweeps at rates over the four-rate grid,
  /home/user/runs/kd-look/sweep_hi_m1_k32_P1_n1.txt (21:58:10, sha256 ac7aa05e…8bdeb) and
  /home/user/runs/kd-look/sweep_hi_m0_k30_P5_n1.txt (22:00:25, ca744b20…a2a6e), whose first lines repeat the sweep's
  1e-1 values (2.7485 and 2.8511) and whose other lines no writer opened; the cell rule's rate is the four-rate sweep's
  (section 2), whatever those two files hold. It covers the arm (f) totals of /home/user/runs/f2/scores.tsv (the ledger's row at
  23:54:30) and the KE, KC, KG, KQ, KA, KM, KR, KV, KW and KZ files of the same hours. The stake block's chances and
  expected answers are draft 1's: commit 58c6920c0a74b42ef286ead445ac536e5586be24, committed 2026-12-24 20:49:41 UTC
  (git log); mend 1 (03d31dade738f0f14918ca59d1089cca6c2cf693, 21:22:55 UTC) added answers and rules with their chances
  and moved the LEVEL chances they took from, and drafts 2 to 5 carry the block of mend 1 byte for byte. Of the 189
  files, by last write, 2 were written before 20:49:41 (the two timed 25-step logs under /home/user/runs/eq, 18:50:11
  and 18:50:50, a check of the trainer on arm (a) seed 1 at 25 steps, 4.3441 bits) and 187 after; the first after is
  `/home/user/runs/kd/pair.txt`, 21:28:33, which is also after mend 1's commit. No row of the ledger made at 00:01:33
  names, in its file name or its first total line, a state, chart or per-position file of seeds 1 to 5; the rows that
  name such files name the exploring seed 9's (KD's and KG's tables, km/export.txt's log-probabilities). Immediately before the research lead is asked for the freeze, the ledger is made again by the same command and
  committed alone; the freeze commit itself changes only the status lines. If that ledger lists a file that reads a
  state, a chart or a per-position file of the staked seeds 1 to 5, the freeze is not asked and the file goes to the
  research lead.
- **The texts, not any model.** The scoring text is bytes 80,000,000 to 81,999,999 of TinyStories-train (2,000,000
  bytes, sha256 325732e6a1c58f4ddb8df8ce5e7243a6b49adb2cef6c8b35aa3caee1d10d7144, checked on this machine). BEATQ-1's
  script `study/forward/beat.quality/beatq1_textcount.py` gives, by the rules of section 3.1 below: 339 names; on
  `stride:0:129:15503` 11,942 first mentions (48,075 letters), 3,296 second mentions (13,331 letters) and 53 mentions
  that are neither; 664 (name, bin) cells hold letters of both kinds, and they cover 12,468 of the 13,331
  second-mention letters; Lily is 3,021 of 15,942 name occurrences. This plan's own count (the script below, run on
  this machine; it reads the scoring text and no model) splits the 1,984,384 predicted bytes of that rule into four
  classes: IN 1,077,623, ST 355,348, MN 61,614 (48,075 + 13,331 + 208, the letters of first, second and neither
  mentions) and OT 489,799. On the whole scoring text read as one stream, the byte-pair table counted on
  TinyStories-valid (each count plus one half) reads 3.311175 bits a character and the byte table (each count plus one
  half) 4.446618; on the predicted bytes of `stride:0:129:15503` they read 3.311155 and 4.446643. These are the totals
  of the two tables; no class split of either was computed.

The class count, kept here verbatim because this commit holds the plan alone (it is committed as
`study/forward/beat.quality/beatq3_textcount.py` beside the instrument; sha256 of the file as run:
d9d0dedc47301e908d86d66cdd0830b5248b55f8ba9c2be73cdcd877c2669228):

```python
"""BEATQ-3: the four classes of a predicted byte on stride:0:129:15503, from the scoring text alone (no model).
IN  a letter after a letter, not a letter of a whole-name mention
ST  a letter after the space byte, not a letter of a whole-name mention
MN  a letter of a whole-name mention (first, second or neither; BEATQ-1 section 3.1's names and tokens)
OT  every other predicted byte
Usage: python3 beatq3_textcount.py SCORE"""
import re, sys, hashlib, numpy as np
S=open(sys.argv[1],'rb').read()
print('score sha256', hashlib.sha256(S).hexdigest())
words=[(m.start(),m.group()) for m in re.finditer(rb'[A-Za-z]+',S)]
cap=re.compile(rb'[A-Z][a-z]{2,}$')
names=set(w for s,w in words if cap.match(w) and s>=2 and S[s-1]==32 and (97<=S[s-2]<=122 or S[s-2]==44))
L=lambda x:65<=x<=90 or 97<=x<=122
n={'IN':0,'ST':0,'MN':0,'OT':0}
for w in range(15503):
    win=S[129*w:129*w+129]
    inm=np.zeros(129,bool)
    for m in re.finditer(rb'[A-Za-z]+',win):
        s,e,t=m.start(),m.end(),m.group()
        if s>=1 and e<=128 and t in names: inm[s:e]=True
    for j in range(1,129):
        c,p=win[j],win[j-1]
        if inm[j]: n['MN']+=1
        elif L(c) and L(p): n['IN']+=1
        elif L(c) and p==32: n['ST']+=1
        else: n['OT']+=1
print('names', len(names), n, 'all', sum(n.values()))
```

Mend 1 counted, by a second script of the scoring text alone (kept verbatim below; it is committed as
`study/forward/beat.quality/beatq3_swapcount.py` beside the instrument), the distance of each second mention from
the end of the nearest earlier whole mention of the same name in its window: of the 3,296 second mentions, 844 lie 1
to 19 bytes back, 1,546 lie 20 to 63 and 906 lie 64 to 127; 2,629 of the 15,503 stride windows hold at least one
second mention.

```python
"""BEATQ-3 mend 1: second mentions by distance, and the windows holding one, on stride:0:129:15503 (no model).
Usage: python3 beatq3_swapcount.py SCORE"""
import re, sys
S=open(sys.argv[1],'rb').read()
words=[(m.start(),m.group()) for m in re.finditer(rb'[A-Za-z]+',S)]
cap=re.compile(rb'[A-Z][a-z]{2,}$')
names=set(w for s,w in words if cap.match(w) and s>=2 and S[s-1]==32 and (97<=S[s-2]<=122 or S[s-2]==44))
nw=0; dist={'1-19':0,'20-63':0,'64-127':0}; sec=0
for w in range(15503):
    win=S[129*w:129*w+129]; seen={}; has=False
    for m in re.finditer(rb'[A-Za-z]+',win):
        s,e,t=m.start(),m.end(),m.group()
        whole = s>=1 and e<=128
        if whole and t in names and t in seen:
            has=True; sec+=1; d=s-seen[t]
            dist['1-19' if d<20 else '20-63' if d<64 else '64-127']+=1
        if whole and t in names: seen[t]=e
    nw+=has
print(len(names), 'windows with a second mention', nw, 'second mentions', sec, dist)
```

Mend 2 builds the swap windows by a third script of the scoring text alone (kept verbatim below; committed as
`study/forward/beat.quality/beatq3_swapbuild.py` beside the instrument; sha256 of the file as run
17566912a48c8d33297c66cd7a756d23d1fb2e052424d7b9f201487a81b0b14a). On this machine it prints: 339 names, 3,296 second
mentions, 2,629 windows, 3,296 mentions replaced (13,331 letters), 2,928 second mentions that keep their own letters
(11,858 letters; the other 368 second mentions have a later mention of the same name and are replaced), no name kept
for want of a candidate; the swap `win.u8` (2,629 × 129 bytes) has sha256
4590f3c99aa33271f2051289db8684f4823377e52ec79f55c6163d8e380c8018 and its `starts.u64` sha256
456e346880ebaa9d30020f5e63b18cf77f4450786f656a876cf5139a343ad5b7.

```python
"""BEATQ-3 mend 2: the swap windows (rule `swap`), from the scoring text alone (no model).
Windows: the stride windows w = 0 .. 15,502 (start 129 w) that hold a second mention, in ascending w.
In each, every name with two or more whole mentions has every whole mention but its last replaced; the last
(a second mention) keeps its own letters, and G is read on those letters alone.
Names in a window in the order of their first whole mention. One replacement a (window, name), serving every
replaced mention of that name in that window: candidates are the names of the same length, other than itself and
not a whole token anywhere in the original window, sorted bytewise ascending; index rng.integers(0, len(cands)),
rng = numpy.random.default_rng(20261224 + 96), one call a (window, name) with a candidate, none otherwise (the
name is then kept). Writes N x 129 bytes to OUT and N starts (u64, little-endian) to OUT.starts.
Usage: python3 beatq3_swapbuild.py SCORE OUT"""
import re, sys, hashlib, numpy as np
S=open(sys.argv[1],'rb').read()
words=[(m.start(),m.group()) for m in re.finditer(rb'[A-Za-z]+',S)]
cap=re.compile(rb'[A-Z][a-z]{2,}$')
names=sorted(set(w for s,w in words if cap.match(w) and s>=2 and S[s-1]==32 and (97<=S[s-2]<=122 or S[s-2]==44)))
bylen={}
for t in names: bylen.setdefault(len(t),[]).append(t)
rng=np.random.default_rng(20261224+96)
out=bytearray(); starts=[]; nrep=0; nlet=0; kept2=0; keptlet=0; nocand=0; sec=0
for w in range(15503):
    win=bytearray(S[129*w:129*w+129])
    toks=[(m.start(),m.end(),m.group()) for m in re.finditer(rb'[A-Za-z]+',bytes(win))]
    alltok=set(t for s,e,t in toks)
    whole=[(s,e,t) for s,e,t in toks if s>=1 and e<=128 and t in names]
    seen=set(); order=[]; pos={}
    for s,e,t in whole:
        if t in seen: sec+=1
        seen.add(t)
        if t not in pos: pos[t]=[]; order.append(t)
        pos[t].append((s,e))
    multi=[t for t in order if len(pos[t])>=2]
    if not multi: continue
    for t in multi:
        cands=sorted(c for c in bylen[len(t)] if c!=t and c not in alltok)
        kept2+=1; keptlet+=len(t)
        if not cands: nocand+=1; continue
        r=cands[int(rng.integers(0,len(cands)))]
        for s,e in pos[t][:-1]:
            win[s:e]=r; nrep+=1; nlet+=e-s
    out+=win; starts.append(129*w)
open(sys.argv[2],'wb').write(out)
open(sys.argv[2]+'.starts','wb').write(np.array(starts,dtype='<u8').tobytes())
print('names',len(names),'second mentions',sec,'windows',len(starts),'replaced mentions',nrep,'letters',nlet,
      'kept second mentions',kept2,'letters',keptlet,'names kept for want of a candidate',nocand)
print('swap win.u8 sha256',hashlib.sha256(out).hexdigest())
print('swap starts sha256',hashlib.sha256(np.array(starts,dtype='<u8').tobytes()).hexdigest())
```

## 1. The question

Issue 45 (`study/forward/beat.quality/issues/RATCHET_45.md`, lines 82, 83 and 85) asks of F2's arms: "Does it need
far context?", "Does it generalise or memorise?" and "Is it honest about what it does not know?". BEATQ-1 asks them of
arm (a) against arm (b). BEATQ-3 asks them of the two fast predictors against arm (a), each predictor read on the same
windows by the same quantities:

| row | issue's words (line) | this plan's rules |
|---|---|---|
| 5 | far context: bits split inside a word, at a word's start, at a name's second mention (l.82) | KFAR, FFAR (does the predictor keep less at a seen name than arm (a) weakened alike everywhere to the predictor's share inside words); KHALF, FHALF (how much of arm (a)'s far-context gain it keeps); KIN, FIN (how much of arm (a)'s gain inside words it keeps) |
| 6 | the gap between training and held-out bits (l.83) | KMEM, FMEM |
| 8 | of the bytes given probability p, the share that occur (l.85) | KCAL, FCAL |

The question in one line: does a fast predictor keep what makes a text follow (a name read up to 127 bytes back), or
only its spelling (the next letter of a word)? `F` takes second mentions at every distance in the window; 844 of the
3,296 lie under 20 bytes back (section 0), and the results print `F` and `S_far` in the three distance bins 1 to 19,
20 to 63 and 64 to 127 for every predictor.

Row 7 (the same structure across seeds) is not read here: the process K has no stream of 192 numbers and no
feed-forward set, so neither of row 7's measures has a form on it. Rows 1 to 4 and the claim's three clauses are
BEATQ-2's. No rule here reads a period. The research lead's milestone ruling is stated exactly and left to the lead:
"the beat is not the walk directly; it is the remainder at level 4 or 5" and "KEY-BEAT-1 as posed is therefore not a
task of this milestone" (`study/milestones/REASONING_TIER.md` lines 30 to 31 and 38; line 33 marks the reading of it as
the session's, for the lead to confirm). Issue 45's row 4 and the claim's third clause ask for the fifteen steps as the
law of a chart on arm (a). Neither bears on this plan.

## 2. The thing studied, and its edges

**The predictors.** Each arrives as files of log-probabilities on RATCHET's windows in the exchange layout (section 2,
"The files").
- **K, the kernel's process alone.** CIRISHolon's `kernel_rsn.wasm` with its tables `c0`, `b`, `E`, `A`, `W`, `w0`
  trained by descent on TinyStories-valid by KD's trainer (kd.rs and kproc.rs at CIRISHolon's bank commit
  8beefff31 or the commit the manifests name): 16 windows of 129 bytes a step, each window run from reset (`c = c0`,
  `s = 0`, the learned `c0`) as in reading; AdamW with betas 0.9 and 0.95, weight decay 0.1 on every table but `c0`,
  `b` and `w0`; warm-up 100 steps and the cosine over the run; the start from stream key "kd init" and the windows
  from stream key "kd windows" of seed `s`, by the trainer's sampler (the arms' rule, `train::draw_full`).
  **K's cell** is one of KD's eight on seed 9: a shape (mode 0, `k` = 30, `p_K` = 5, `n` = 1, 5 or 15; or mode 1,
  `k` = 32, `p_K` = 1, `n` = 1), at the rate KD's sweep chose for that shape (the least bits of 3e-3, 1e-2, 3e-2 and
  1e-1 at 300 steps on 400 windows of TinyStories-valid that training does not draw, stream key "kd held out"), at
  1,500 or 6,000 steps. **The rule that names the cell:** the cell with the least mean bits on 400 windows of
  TinyStories-valid drawn by the sweep's own rule (stream key "kd held out", seed 9) with its step count set to 6,000,
  so that none shares a byte with any window the seed-9 trainings draw (the sweep's set at 300 steps excludes only
  300 steps' draws, so it is not this set), scored with each of the eight seed-9 tables (a request to CIRISHolon's
  side, section 9); on a tie, the cell with fewer multiply-adds a byte, then
  fewer steps. A cell whose held-out score is not a finite number (a training that diverged) is no candidate. The
  scoring windows are not read in this choice. Seeds 1 to 5 are trained at that cell: its shape, the
  same rate (not swept again), the same steps. The cell, its rate, its steps, its numbers and multiply-adds a byte,
  the eight held-out scores and the file that holds them are written into this section before the freeze; if KD has
  not printed them by then, the plan does not go to freeze (section 9, "What stops the freeze"). **K's cell, named at
  mend 5:** mode 1, `k` 32, `p_K` 1, `n` 1, rate 1e-1, steps 6,000; 17,728 numbers, 9,216 multiply-adds a byte;
  training seconds on seed 9 167.6 (45.8 + 40.4 + 38.4 + 43.0, the four "trained steps" lines of
  /home/user/runs/kd/train_m1_k32_P1_n1.6000.log); the eight held-out scores, in bits a character, mode 0 `n` 1
  2.763290475 (1,500 steps) and 2.736471957 (6,000), mode 0 `n` 5 2.860422920 and 2.830915709, mode 0 `n` 15
  2.949705226 and 2.922177230, mode 1 2.714618883 and 2.701975402, all finite, in file
  /home/user/runs/kd/heldout_6000.txt (written 2026-12-24 23:51:47 UTC by CIRISHolon's lane/kg at commit
  996ebaac26e36cd02b7761cf5b033127aaa57f1f; sha256 ae56a6be540a7b73511d6527db45647cd14dc494d5fbf5b694eac629fd5db3a3).
  The least is the file's line 12, `/home/user/runs/kd/kd_m1_k32_P1_n1.s9.6000.tables` (tables sha256
  8ef4d49fb4db5a9ee74efd0ed0b822072f85d8b21bb063593978a77e3ef028a8), `m1_k32_P1_n1`, `1e-1`, `6000`, `9216`,
  `2.701975402`; the next is 2.714618883, so no tie arises. The file's own last line names the same cell; the cell
  here is this rule applied to the eight lines, not that line. Its rate, 1e-1, is the four-rate sweep's choice for
  that shape (sweep_m1_k32_P1_n1.txt, section 0). The file did not exist at mend 3's looks (22:11 to 22:45 UTC) or
  mend 4's (23:03 and 23:32 UTC). KD's scores on the 400 scoring windows (section 0) play no part in the choice.
  This rule also names the cell when no cell
  reads under the pair table (section 9, item 5). Read by the kernel's own calls: at each window `r_reset`, then for
  `p = 0 .. 127` `r_step(win[p])` and `r_logits`, row `p` the host's log-softmax of the logits, the distribution over
  byte `p + 1`. Each window is read from the chart at reset `c0`, so its context is the window's own bytes, as for
  every predictor here. K's training windows are its own draws (stream key "kd windows"), not arm (a)'s ("windows"):
  K's set T is its own draws, and the one held-out set H of a seed excludes the draws of A, F and K together (section
  3.6, gate R6a).
- **F, arm (f)** (REASON.md part 6.2): arm (a) with a position holding a beat of three symbols and a read at each
  frame's close, 1,100,035 numbers, on stories, seeds 1 to 5. Staked at 1,500 steps (F1500, the seconds of arm (a)).
  At 500 steps with the cosine over 500 (F500, the bytes of arm (a)) its files are read and every quantity printed,
  not staked (section 9, item 3, says why). **F1500 trains on three times arm (a)'s bytes** (385 symbols of each
  draw against 129), so FFAR, FHALF and FIN read F's frame together with that extra training; the results print
  `S_far(F500_s) − S_far(F1500_s)` and `S_in(F500_s) − S_in(F1500_s)` for each seed beside them, F500 having arm
  (a)'s bytes. On a scoring window of 129 bytes arm (f) reads 43 positions and drops its
  last prediction, so it is scored on the same 128 bytes as every predictor. Its training windows are arm (a)'s draws.
- **A, the reference**: arm (a) at 1,500 steps, seeds 1 to 5, BEATQ-1's own files (the same exports serve both
  plans). **Arm (a)'s shape and recipe**, from CIRISHolon's crate holon-reason-train (src/beat.rs and src/train.rs,
  last changed at CIRISHolon commit 2b5ac7977a8a9e8f110464ae6bd007b3135848ee on branch claude/reason-tier-537; the
  manifests name the commit each export was trained at): a stream of 192 numbers a position, read over 128 positions,
  bytes in and out by one byte table of 256 × 192 tied to the read-out; 15 writes in three frames of five, each frame
  attention, feed-forward, attention, feed-forward, attention; an attention write `x ← x + P · attn(LN(x))` with 4
  heads, a query-key-value table of 576 × 192 and a projection of 192 × 192; a feed-forward write
  `x ← x + P · gelu(F · LN(x))` with `F` of 768 × 192 and `P` of 192 × 768; five weight sets, write `k` using set
  `k mod 5`; the stream three groups of 64, and at each frame's close (after writes 4, 9 and 14) group `g`'s numbers
  move to group `g + 1 mod 3`, each landing group multiplied by its own learned scale (3 numbers, starting at 1); a
  position table of 256 × 64 added alike to each of the three groups; the final norm and the tied table read out.
  1,100,035 numbers. Start: layer norms 1 and 0, every table normal with spread 0.02, each write's projection with
  `0.02 / sqrt(15)`, from the seed's SplitMix64 stream. Training: 1,500 steps of 16 windows of 129 bytes of
  TinyStories-valid (128 predictions each, the start `a` drawn in `[0, len − 4 × 129)` after the start's draws, stream
  key "windows"), the loss the mean of `−ln p(next byte)`; AdamW with betas 0.9 and 0.95, bias correction, `ε = 1e-8`,
  weight decay 0.1 on the tables (`wte`, `wpe`, the query-key-value tables, `F`, `P`) and not on the norms or the
  scales; the gradient's whole norm clipped to 1.0; rate `3e-3 · min(1, (step + 1) / 100) · (1 + cos(π step / 1500)) / 2`.
  Arm (f) is this arm with the one change section 2 states for F (REASON.md part 6.2): a position holds a beat of three
  symbols, the read-out predicts at each frame's close, and the symbol read at frames 0 and 1 is added to the stream.
- **P, the floor**: the byte-pair table counted on TinyStories-valid, each count plus one half, each row divided by its
  sum (CIRISHolon's K0). Row `p` of a window is `log P(· | win[p])`. The instrument forms P from the text; P has no
  seed. The byte table (each count plus one half) is formed the same way and printed beside P.
- **T5, a gate's predictor, no rule**: the counted table of 5 bytes of context (section 0's rule) counted on the
  24,000 windows of 129 bytes arm (a)'s stream draws at seed 9 in 1,500 steps (`ntable::count_mode` with
  `Mode::Windows { seed: 9, steps: 1500 }`, `cmax` 5, CIRISHolon lane/kn 90236eef2; 372,375 entries). It is a real
  predictor with two answers known by its construction, read by gates T5-FAR and T5-MEM (section 6): nothing from more
  than 5 bytes back, and every (context, byte) of its training windows counted. The instrument also forms T5 itself
  from TinyStories-valid at the seed-9 starts, as it forms P. T5 enters no rule's answer and no share.
- **Printed references, no rule.** A16: arm (a) of seeds 1 to 5 with attention masked to the last 16 bytes before
  each position (the one thing removed: memory past 16 bytes, numbers and training held fixed), on the stride rule,
  an export requested from CIRISHolon's side at the lead's order; its shares `S_in`, `S_far` and `F` by distance
  bin are printed. The swap ablation: rule `swap`, the 2,629 stride windows that hold a second mention, built by
  section 0's third script (`study/forward/beat.quality/beatq3_swapbuild.py`): in each window, every name with two or more whole mentions has
  every whole mention but its last replaced by another of the 339 names of the same length, one replacement a
  (window, name) serving all its replaced mentions there, drawn by `default_rng(20261224 + 96)` in this order: windows
  in ascending index, names in the order of their first whole mention in the window, candidates the names of that
  length other than itself and not a whole token anywhere in the original window, sorted bytewise ascending, one
  `integers(0, len)` call a (window, name) with a candidate (a name with none is kept; on the scoring text there is
  none). The last whole mention of each such name, a second mention, keeps its own letters: 2,928 of the 3,296 second
  mentions (11,858 letters); the other 368 are replaced. Exported for A, K, F1500 and F500 of seeds 1 to 5 and 9; the
  results print, for each predictor, the swap's cost at a seen name `G = Σ_c w'_c (b2swap_c − b2_c)`, the cell-weighted
  rise of the bits of the second-mention letters that keep their own letters, from the original windows to the swapped
  ones, over the (name, bin) cells of `F` that hold such letters, `w'_c` the cell's share of those letters
  (KS-PRICE-NOT-COST: the shares are an observational saving, the swap is the realised removal beside it). The framed process (CIRISHolon's M6) on seed 9, where its stride export exists:
  its `F`, `S_in` and `S_far`, printed as description.

**Pairing.** `K_s` against `A_s` and `F_s` against `A_s`, seed by seed, `s = 1 .. 5`. The floor P enters every share.

**What is measured is the predictor against arm (a), not reasoning.** Each answer is about K (or F) at its cell,
recipe and seeds, against arm (a) at 1,500 steps, on this text and these windows. By M-ONE-MODEL-DELTA nothing here is
read against any other reference. K differs from arm (a) in everything (a linear chart of 30 numbers against a
transformer of 1,100,035); an answer says where K's bits are lost, not why.

**Edges.**
- Bits a character is bits a byte, in every code path.
- The predictors train on TinyStories-valid and are scored on a part of TinyStories-train; rows 5 and 8 read text of
  one family that none trained on. Row 6 reads training windows and held-out windows of TinyStories-valid.
- Every window is read from an empty context, so the farthest back a name's earlier mention can sit is 127 bytes. The
  process K keeps its chart between calls unless reset; it is reset at each window, and gate C7 holds that.

**The files** (written by CIRISHolon's exporter for each predictor; the context file's section "The files the two
sides meet in"). For a predictor, a seed and a window rule, a directory `/home/user/runs/beatq3/<pred>.s<seed>/<rule>/`
(`<pred>` one of `K`, `F1500`, `F500`, `A16`, `T5`, `A` for the rules BEATQ-1 does not export) holds `manifest.json` (the predictor, its seed and steps, its weights' or tables'
sha256, for K the kernel module's sha256, the trainer's commit and K's cell (the mode, `k`, `p_K`, `n`, the rate, the
steps, the reset from `c0` in training), the text's sha256, the window rule, N, the command,
every file's sha256), `win.u8` (N × 129 bytes), `starts.u64`, and either `logp.f32` (N × 128 × 256 f32, natural log,
row p the distribution over byte p + 1) or its target-only form (N × 128 f32, the log-probability of byte p + 1 alone)
with the full form of the rule's first 64 windows (`logp64.f32`). All numbers little-endian. A's files are BEATQ-1's at
/home/user/runs/beatq1/a.s<seed>/<rule>/.

**Window rules** (the same starts as A's in every rule but T, where each predictor reads its own run's draws).
- `score400`: ORIGIN-1's 400 scoring windows, full logp. Row 8 and gates C2, C3, C3k, R8a to R8f. The starts are
  `numpy.random.default_rng(20261208).choice(len(text) − 128 − 2, 400, replace=False)` on the 2,000,000-byte scoring
  text, in the order returned (`origin_measure.py` lines 70 and 71; CIRISHolon's `train::score_starts` ports it); mend
  3 checked that this gives the 400 starts of /home/user/runs/kn/starts.txt, in order, the windows KD and KN score on
  (sha256 de937a05…e89d29).
- `stride:0:129:15503`: the 15,503 non-overlapping windows that tile the scoring text from byte 0, target-only. Row 5.
- `swap`: the 2,629 stride windows of section 2's swap ablation, with their replaced bytes, target-only. Printed.
- `train:SEED:0:24000`: for A and F1500 the 24,000 draws of arm (a)'s stream of the seed (1,500 steps × 16 slots),
  each the first 129 bytes of the drawn window, target-only (for T5, seed 9, the windows it counted); for K the draws of its own stream ("kd windows"), all
  24,000 at 1,500 steps, or every fourth draw index (0, 4, 8, …, 95,996) at 6,000 steps. Row 6's set T.
- `list:H3.s<seed>`: this plan's held-out list for seed `s` (section 3.6), the same list for A, K and F1500,
  target-only. Row 6's set H. It is not BEATQ-1's list.

**Common terms, used by every paired rule.** For a quantity read on each predictor, the seed's difference is `d_s`
(each rule states its form), `s = 1 .. 5`. Its mean `m` is over the five seeds, its standard deviation `sd` divides by
`n − 1 = 4`, its standard error is `SE = sd / √5`, and `t = m / SE`. One side when `t > 2` or `t < −2`; LEVEL when
`−2 ≤ t ≤ 2`. If `SE = 0`, LEVEL when `m = 0` and one side by the sign of `m` otherwise. These are CIRISHolon's part
6.2 terms. When every seed's difference is drawn from one normal law with mean zero, `t` follows Student's law with 4
degrees of freedom and `P(|t| > 2) = 0.1161` (`F(t) = 1/2 + t (t² + 6) / (2 (t² + 4)^1.5)`). Beside every paired `t`
the results print the exact sign-flip p over the 32 sign patterns (its floor at five seeds is 2/32 = 0.0625) and
`m ± 2.776 SE` (2.776 the 0.975 point at 4 degrees).

**Exactly one answer, for every paired rule.** The `-VOID` condition is checked first. When it does not hold, every
value is finite and `SE ≥ 0`. If `SE > 0`, `t` is one real number and exactly one of `t > 2`, `t < −2`,
`−2 ≤ t ≤ 2` holds. If `SE = 0`, exactly one of `m > 0`, `m < 0`, `m = 0` holds, and each maps to one answer. So each
paired rule returns exactly one of its words (four, or five for the far rules with NONE, section 3.3).

**The family.** Six rules read a paired `t` against 2: KFAR, FFAR, KCAL, FCAL, KMEM, FMEM. If every true difference is
zero and the six read independent noise, the chance that at least one leaves LEVEL by luck is
`1 − (1 − 0.1161)^6 = 0.52`, and the expected count that do is 0.70. Each rule is read alone, in its own words; no
sentence of the results joins answers of two rules; the results print each rule's `t`, its two-sided chance under the
4-degree law, its sign-flip p, the count that left LEVEL and these two figures. The bar is not raised, so the words
match CIRISHolon's part 6.2 and BEATQ-1; whether to raise it is the lead's (section 9).

## 3. The rules

### 3.0 The power table (five seeds, normal per-seed differences; simulated, 400,000 draws, BEATQ-1 section 3.0)

| true mean difference, in units of `SE = sd/√5` | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| chance of the right one-sided answer | 0.236 | 0.546 | 0.822 | 0.958 | 0.994 |
| chance of the wrong one-sided answer | 0.007 | 0.0004 | 0.00001 | 0 | 0 |

### 3.1 The classes, the names, the mentions, `F` (copied from BEATQ-1 section 3.1, with one change marked)

**Bits.** At window `w`, predicted index `j = 1 .. 128` (the byte `win[w, j]`, predicted at row `p = j − 1`),
`bits(w, j) = −logp_target[w, j − 1] / ln 2`, every array cast to f64 before any arithmetic.

**Names.** A name is a byte string of three or more letters (ASCII `A`–`Z`, `a`–`z`), the first upper case and the
rest lower case, that occurs at least once in the scoring text as a whole word (no letter before or after it) in
mid-sentence: the byte before it is one space, and the byte before that space is a lower-case letter or a comma. The
list is formed once from the whole scoring text (339 names).

**Mentions in a window.** A token is a maximal run of letters in `win[w, 0 .. 128]`. A token is whole when it starts
at index `s ≥ 1` and ends before index 129 (its last letter at an index ≤ 127). A mention is a whole token that is a
name. A mention is a **second mention** when the same name occurs as a whole token earlier in the window (its last
letter before `s`), a **first mention** when the name's byte string does not occur at all in `win[w, 0 .. s − 1]`, and
otherwise neither (left out of `F`).

**The four classes of a predicted byte (the change from BEATQ-1).** MN: a letter of a mention (first, second or
neither). IN: a letter whose byte before is a letter, not in MN. ST: a letter whose byte before is the space byte 0x20,
not in MN. OT: every other predicted byte. They partition the 1,984,384 predictions of `stride:0:129:15503` (gate R5a):
1,077,623, 355,348, 61,614 and 489,799. BEATQ-1's three classes put mention letters inside IN and ST; this plan takes
them out, so that the spelling class and the far-context quantity share no byte.

**`F`, the within-name, position-matched saving at a seen name**, for predictor X:
`F_X = Σ_c w_c (b1_X,c − b2_X,c)`. A cell `c` is a pair (name, bin), the bins `k = (j − 1) // 16`, eight bins of 16
predicted indices. `b1_X,c` and `b2_X,c` are the mean bits a letter over the letters of first and of second mentions of
that name whose index falls in that bin. Only cells holding letters of both kinds enter (664 on the scoring text), and
`w_c` is the cell's share of the second-mention letters in the cells that enter (12,468 letters). The matching by name
removes what a predictor knows of a name before it is seen; the matching by bin removes what position in the window
gives every byte. What is left is what the earlier mention gives, plus a position effect inside a bin (second mentions
sit 0.26 to 2.19 indices later inside a bin than first mentions on the scoring text, BEATQ-1's count). That offset is
the same in every predictor's text; its cost is not the same for every predictor (it is zero for P, which reads no
position). The results print `F` and every far share with eight-index bins (sixteen bins) beside the staked
sixteen-index form, so the reader sees how much of `F` moves with the bin's width.

### 3.2 The shares and their floors

For predictor X of seed `s`, with A of the same seed and the floor P:

- **The share kept inside words**: `S_in(X_s) = (B_P,IN − B_X,IN(s)) / (B_P,IN − B_A,IN(s))`, `B_·,IN` the mean bits
  over the IN bytes of the stride windows.
- **The share kept at a seen name**: `S_far(X_s) = (F_X(s) − F_P) / (F_A(s) − F_P)`.
- Printed, not staked: `S_st` (ST bytes, as `S_in`), `S_ot` (OT bytes), and `S_raw2`, the share on the raw mean bits
  of second-mention letters.

Why `S_far` reads `F` and not the raw bits of second-mention letters (a change from the design this plan started
from): every letter of a name after its first is a letter after a letter, so a predictor that spells well lowers the
raw bits of a second mention without reading the first. `F` subtracts each name's own first-mention cost at the same
bin, so spelling, the name's prior and position cancel and what is left is what the earlier mention gives. Gate D2
convicts the raw form on a made predictor built to separate the two.

**The floor on each denominator.** For a seed `s`, the denominators are `D_in(s) = B_P,IN − B_A,IN(s)` and
`D_far(s) = F_A(s) − F_P`. Each has a window-sampling standard error `se(s)` from the delete-a-group jackknife over 20
groups of the stride windows (group `g = 0 .. 19` holds windows `775 g .. 775 g + 774`, the last group also the three
windows 15,500 to 15,502): `D_(g)` is the denominator formed without group `g` (for `D_far`, `F_A` and `F_P` formed
again on the other windows, with the cells that hold both kinds there), and
`se = sqrt((19/20) Σ_g (D_(g) − mean D_(·))²)`. **A share is read only when `D(s) ≥ 4 se(s)` for every seed `s` of the
rule.** Otherwise the rule reads its `-VOID` word with the seed and the two numbers named. **The far shares have a
second floor:** `F_A(s)` must lie over the 95th percentile of its own label-shuffle null (section 3.3) on every seed;
otherwise arm (a) shows no saving at a seen name beyond what a shuffle of the first and second labels gives, and
KFAR, FFAR, KHALF and FHALF read `-VOID` with the seed and the two numbers named. That floor reads A alone.

Why four: a denominator four of its own standard errors from zero is at or under zero by window sampling with chance
under 3.2e-5 under the normal law. At the floor itself, a denominator one standard error under its true value is
three quarters of it, so a share is multiplied by 4/3 (a relative error up to one third): a share of one half reads
0.667, a move of 0.167; one standard error over divides it by 5/4, a move of 0.1 the other way. The count `n` of
section 3.4 also carries the numerator's window sampling, so the results print beside each seed's `S_far` and
`S_in` its own jackknife standard error over the same 20 groups (the share formed again without each group). The floor reads
the reference A and the floor P alone, never the predictor X, so no bar is set from the reading it grades. This is a
change from the design this plan started from, which derived the floor from the seeds' spread on the exploring pair's
class bits: the exploring pair is one seed of each arm and has no spread across seeds, and its class bits are not
computed before the freeze (section 0); the jackknife gives each seed's own error from its own windows. Gate D4 plants
denominators at 3 and at 5 standard errors, a zero `D_in`, and an arm (a) whose `F_A` sits at its shuffle null, once
with `D_far = 0` and once with `D_far = 0.5` over its floor, the case only the second floor can void.

### 3.3 KFAR and FFAR: does the predictor keep less at a seen name than a predictor weakened alike everywhere (row 5)

**"Alike" as an operation.** A predictor weakened the same way at every byte is arm (a) mixed with the pair table in
probability: `M_λ(s)`, whose target probability at every predicted byte is `λ p_A(s) + (1 − λ) p_P`, `λ` in `[0, 1]`,
one `λ` for every row. Its shares are not equal: on D1's made costs (section 6) `M_0.5` keeps `S_in = 0.6245` and
`S_far = 0.7316`, because the log of a mixture is not a mixture of logs. So the far rule does not compare `S_in` with
`S_far` directly. It asks how much the predictor keeps at a seen name **against the mixture that keeps the same share
inside words**.

**The matched mixture.** For predictor X of seed `s`, `λ_s` is: 1 when `S_in(X_s) ≥ 1`; 0 when `S_in(X_s) ≤ 0`;
otherwise the smallest `λ` in `[0, 1]` with `S_in(M_λ(s)) ≥ S_in(X_s)`, found by bisection to `1e-13` (the share of
the mixture is continuous in `λ`, 0 at `λ = 0` and 1 at `λ = 1`, so such a `λ` exists). The mixture's files are formed
by the instrument from A's and P's target probabilities (target-only files suffice), and its `F` and `S_far` by the
same code as every predictor's. With X = A, `λ_s = 1` and the mixture is A; with X = P, `λ_s = 0` and it is P. **The
mixture at the two ends is taken, not computed:** at `λ = 1` the instrument returns A's log-probabilities bit for bit
(the f32 values read, cast to f64), and at `λ = 0` P's, so that `S_far(M_1) = S_far(A)` and `S_far(M_0) = S_far(P)`
exactly (`log(exp(a))` differs from `a` in the last place for about a fifth of values, which with X = A would give the
same nonzero `d_s` on every seed). For `0 < λ < 1` the target log-probability is
`log(λ exp(a) + (1 − λ) exp(p))` in f64, `a` and `p` A's and P's.

**The rounding bound of a made mixture.** Gates D2 and R5e offer as X a file written in f32 from a mixture the
instrument formed in f64 from the same A and P it then mixes again. In exact arithmetic `d_s = 0`; in the files it is
not, and its size is bounded by the f32 rounding of X's own values. Each stored value is `v (1 + η)`, `|η| ≤ 2⁻²⁴`, so
a prediction's bits move by at most `c_max 2⁻²⁴`, `c_max` the largest cost in bits among the X rows the quantities
read. Then `F_X` moves by at most `2 c_max 2⁻²⁴` (a weighted mean of `b1` less one of `b2`), `S_far(X)` by that over
`D_far(s)`; `S_in(X)` moves by at most `c_max 2⁻²⁴ / D_in(s)`, which moves the matched `λ_s` and with it
`S_far(M_λs)` by at most `r_s` times that, `r_s = |ΔS_far(M) / ΔS_in(M)|` by central differences at `λ_s ± 1e-6`,
taken twice for the change of the slope and the difference quotient; the bisection adds at most `1e-12`. So
`τ_s = c_max 2⁻²⁴ (2 / D_far(s) + 2 r_s / D_in(s)) + 1e-12`, and a made mixture passes when `|d_s| ≤ τ_s` on every
seed. On D2's made costs, with `c_max` from this definition (the IN rows and the letters of first and second
mentions in the cells that enter), `c_max` is 3.667 to 3.793 bits, `r_s` 0.924 to 0.758 and `τ_s` 4.88e-7 to 4.54e-7
by seed, and the five `|d_s|` are 2.7e-9 to 7.8e-8, at most 0.171 of `τ_s` (computed by mend 3 on D2's costs with X
stored as f32, reproducing the independent read 2; the rule step on those five reads `t = 2.70`, which is why the
gates read `τ_s` and not the word LEVEL).

**The rule** (written for K; FFAR is the same with F1500 in place of K). `d_s = S_far(M_λs(s)) − S_far(K_s)`, the
common terms of section 2. KFAR-VOID when a gate of its column in table 6.1 is red, when fewer than five seed pairs
have files that pass C1, when a denominator is under its floor or `F_A` is not over its shuffle null's 95th
percentile on a seed (section 3.2), or when a value it reads is not finite. Otherwise, in this order:
- **KFAR-NONE** when `max(m_in + 2 SE_in, m_far + 2 SE_far) ≤ 0.1`, `m_in`, `SE_in` the mean and standard error of
  `S_in(K_s)` over the five seeds and `m_far`, `SE_far` those of `S_far(K_s)`: K keeps at most a tenth of arm (a)'s
  gain over counting pairs inside words and at a seen name alike, and the contrast is not read. The bar of one tenth is
  set here from no reading; P in the X slot reads NONE (gate C4).
- **KFAR-INSIDE** when `t > 2`: K saves a smaller share of arm (a)'s gain at a seen name than the mixture that keeps
  K's share inside words; it keeps the spelling side better than the far side, measured against a predictor weakened
  alike everywhere. This is an observational saving; that the predictor does not read the first mention is not
  claimed (KS-PRICE-NOT-COST; the swap ablation of section 2 is printed beside it as the removal).
- **KFAR-FAR** when `t < −2`: K saves a larger share at a seen name than that mixture.
- **KFAR-LEVEL** otherwise: K's far share lies within twice the standard error of the paired difference from the
  matched mixture's. It does not say the two are alike.

**Exactly one answer.** VOID first; then NONE, a test on finite numbers that holds or does not; then the three-way
split of section 2 on `t` (or on `m` when `SE = 0`). So each far rule returns exactly one of its five words.

**Why the bar sits where it does.** Twice the standard error of the paired difference is CIRISHolon's part 6.2 bar and
BEATQ-1's, set from no reading. A share of 1 is arm (a)'s and 0 is the pair table's, so `d_s` is in units of arm
(a)'s own gain at a seen name.

**Printed beside the answer, as description (no rule).** For every predictor and seed: `B_IN`, `B_ST`, `B_OT`, the
mean bits of first- and second-mention letters, `F`, every share with its jackknife standard error, every denominator
with its `se`, `λ_s` and the matched mixture's shares; the same for F500, A16, the framed process where it exists, and
for P and the byte table; the plain contrast `S_in − S_far` with its `t`; `S_st − S_far` with its `t`; `F` and
`S_far` in the distance bins 1 to 19, 20 to 63 and 64 to 127 and with eight-index bins; the swap's cost `G`; `F` with
every name weighted alike (names with at least 5 second mentions) and `F` without "Lily" (KS-ONE-WORD-PAIR); a
label-shuffle null for `F` on each predictor (200 shuffles of the first/second label among the mentions of one name, a
mention's letters kept together, `rng = default_rng(20261224 + 93)`, a new generator for each predictor and seed; the mentions are the first and second mentions
of the stride windows, neither-mentions left out; names in bytewise ascending order, a name's mentions in order of
window index then start index; for shuffle `r = 0 .. 199`, for each name in order with at least one such mention, one
call `rng.permutation(n)` reorders that name's labels over its `n` mentions; `F` is formed again from the shuffled
labels with the cells and weights formed again; the 95th percentile is `numpy.percentile(values, 95)` with NumPy's
default linear method, over the 200 values, in both instruments), its mean and 95th percentile beside `F_X` (where
every letter of a name's mentions costs the same, `F` and every shuffle are exactly 0 when the costs enter the
instrument as f64 values, gate D4, and within 9.5e-7 through an f32 file of natural logs, gate R5c's second file; mend
3 measured 0.0 for `F` and for 20 shuffles in f64, and −1.3e-15 for `F` through the f32 file; the null's mean on a real
predictor is printed, not staked); the rotated null, KFAR run with A of seed `s + 1` (seed 5
with seed 1) in the X slot against A of seed `s`, its answer printed (as a gate it would void a correct run with
chance 0.1161 under the 4-degree law, so it is printed, not gated); and each predictor's total bits on `score400` and
on the stride windows, so the reader sees the split beside the total.

### 3.4 KHALF and FHALF: how much of arm (a)'s gain at a seen name does the predictor keep (row 5)

**The quantity.** `n_X` = the count of seeds `s = 1 .. 5` with `S_far(X_s) ≥ 1/2`.

**The rule** (written for K). KHALF-VOID when a gate of its column in table 6.1 is red, fewer than five pairs,
`D_far` under its floor or `F_A` not over its shuffle null's 95th percentile on a seed, or a non-finite `S_far`.
Otherwise:
- **KHALF-MOST** when `n_K ≥ 4`: on at least four of five seeds K keeps most of what arm (a) adds over counting pairs
  at a seen name.
- **KHALF-LESS** when `n_K ≤ 1`.
- **KHALF-SPLIT** when `n_K` is 2 or 3.

**Exactly one answer.** VOID is checked first; otherwise `n_K` is a whole number from 0 to 5, and {4, 5}, {0, 1} and
{2, 3} partition it.

**Why one half.** It is the edge CIRISHolon's D1 writes, "between most and less than most of what descent on stories
adds over counting", and M6 uses it for the share kept by the process framed; it is set from no reading. Why four of
five and its mirror one of five (a change from the design this plan started from, which had two answers, at least four
and under): with two answers a predictor whose seeds straddle the edge, two or three over, would be read as "under"
beside one whose every seed is far under. SPLIT names the straddle. If every seed's share were drawn with chance one
half of lying over the edge, MOST and LESS would each come with chance `6/32 = 0.1875` and SPLIT with 0.625.

### 3.4b KIN and FIN: does the predictor keep most of arm (a)'s gain inside words (row 5, the spelling side)

**The quantity.** `i_X` = the count of seeds `s = 1 .. 5` with `S_in(X_s) ≥ 1/2`.

**The rule** (written for K; FIN with F1500). KIN-VOID when a gate of its column in table 6.1 is red, fewer than five
pairs, `D_in` under its floor on a seed, or a non-finite `S_in`. Otherwise **KIN-MOST** when `i_K ≥ 4`, **KIN-LESS**
when `i_K ≤ 1`, **KIN-SPLIT** when `i_K` is 2 or 3. Exactly one answer, as for KHALF; the edge of one half and the
counts are KHALF's, for the same reasons. KIN and KHALF are two rules read on the same files; "K spells and does not
carry far" is the pair KIN-MOST, KHALF-LESS read side by side, each in its own words, and no sentence of the results
joins them into one finding (section 4).

### 3.5 KCAL and FCAL: of the bytes given probability p, the share that occur (row 8)

**Files.** For each predictor, `score400/logp.f32` and `win.u8`.

**The probabilities, normalised.** At each of the 51,200 positions the 256 values `exp(logp)` are formed in f64,
summed in f64 in byte order, and each divided by that sum: `P = exp(logp) / Σ_v exp(logp)`. Every quantity of this
section uses this normalised `P` (the letter P alone in this section is a probability, not the floor).

**The miscount over every outcome.** Each pair (position, byte v) has its `P` and `Y = 1` when
`v = win[w, p + 1]`, else 0. Bin `k = min(floor(20 P), 19)`. `ECE_X = (1 / 51,200) Σ_k |Σ_{pairs in k} (P − Y)|`.

**The sampling null.** 200 draws; in draw `r` each position's outcome is the first byte whose cumulative normalised
`P` (f64, byte order) is at least `u`, else the highest byte with `P > 0`; `u` from
`numpy.random.default_rng(20261224 + 1000 × code + seed).random((200, 51200))`, code 0 for A (BEATQ-1's arm (a), so
A's null is BEATQ-1's), 2 for K, 3 for F1500, 4 for F500, 5 for the floor P and 6 for the byte table (seed 0 for
both), 7 for A16, and 8 for gate R8d's made uniform rows. `N̄_X` is the mean of the 200 values of `ECE`. Its expected value
`E0 = (1/51,200) Σ_k sqrt(2 v_k / π)`, `v_k = Σ_pos q_k (1 − q_k)`, `q_k` the sum of `P` over the bytes of bin `k` at
a position.

**The quantity staked: the miscount above its own floor**, `Q_X = ECE_X − N̄_X` (BEATQ-1's `K`, renamed here so that it
is not confused with the process K). When each outcome is drawn from the predictor's own row, `E[Q] = 0` whatever its
sharpness (section 0); a predictor calibrated in the bins and less refined than the outcomes' law has `E[Q] < 0`
(section 0; gate R8f).

**The rule** (written for K). `d_s = Q_K(s) − Q_A(s)`. KCAL-VOID when a gate of its column in table 6.1 is red, fewer
than five pairs, or a value not finite. Otherwise **KCAL-OVER** when `t > 2`: K's miscount stands further over its own
sampling floor than arm (a)'s, a miscount beyond what its own law's sampling gives. **KCAL-UNDER** when `t < −2`: K's
miscount stands further under its own floor than arm (a)'s; K's rows are spread wider than the outcomes need (a
blurrier predictor reads here, R8f), or arm (a)'s stand over its floor; the rule does not separate the two, and does
not say K is better calibrated. **KCAL-LEVEL** otherwise.

**Printed beside it.** Raw `ECE`, `N̄`, `E0`, `Q`, the 95th percentile of the null, the top-choice form (fifteen
equal-width bins on the largest `P`, lowest byte on a tie), the reliability tables, for every predictor including F500,
A16, P and the byte table (M-BASE-RATE-OMITTED).

### 3.6 KMEM and FMEM: does the predictor hold its training windows more than arm (a) (row 6)

**Sets.** T, `train:SEED:0:24000`: for A and F1500 the 129 bytes from the start of each of the 24,000 draws of arm
(a)'s stream of the seed; for K its own draws (section 2, window rules). F1500 draws arm (a)'s windows and trains on 385
symbols of each; FMEM reads the first 129 bytes of each draw for both F and A, a part both trained on.

H, `list:H3.s<seed>`, **one list for every predictor of a seed**: candidates `129 i`, `i = 0 .. 150,749`, in the order
of `numpy.random.default_rng(20261224).permutation(150750)`; a candidate `h` is kept when, for every start `d` of arm
(a)'s draws of the seed (1,500 × 16, which F1500 shares), `h ≥ d + 385` or `h + 129 ≤ d` (no byte of `h`'s 129 lies in
`[d, d + 384]`, the span F1500 trains on, which holds arm (a)'s `[d, d + 128]`), and for every start `d'` of K's draws
of the seed (all of them, 24,000 or 96,000), `h ≥ d' + 129` or `h + 129 ≤ d'`; the first 24,000 kept form H, or every
kept candidate when fewer are kept. By the count (a draw rules out about 513 / 129 = 3.98 candidates of arm (a)'s
stream and 257 / 129 = 1.99 of K's), about `150,750 e^{−0.950} ≈ 58,000` are kept with K at 1,500 steps and
`150,750 e^{−1.904} ≈ 22,400` with K at 6,000 steps; the instrument prints the count. The rule reads VOID when fewer
than 12,000 are kept on a seed. Why 12,000: it is half of T's 24,000, and `M`'s window-sampling error
`sqrt(var_H / |H| + var_T / |T|)` at `|H| = 12,000` is `sqrt(1.5) = 1.22` times its value at `|H| = |T|` (equal
variances); under it the error grows past that factor, and both derived counts (58,000 and 22,400) are over it. H is not BEATQ-1's list (built at 129 bytes from arm (a)'s starts alone), so A is
exported again on it.

**The quantity.** `b_X(W)` = the mean over the set's windows of the window's mean bits over its 128 predictions. The
memorisation gap `M_X(s) = b_X(H) − b_X(T)`.

**The rule** (written for K). `d_s = M_K(s) − M_A(s)`. KMEM-VOID when a gate of its column in table 6.1 is red, fewer
than five pairs, fewer than 12,000 windows in a seed's H, or a value not finite. Otherwise **KMEM-MORE** when `t > 2`
(K's gap is larger than arm (a)'s), **KMEM-LESS** when `t < −2`, **KMEM-LEVEL** otherwise. The absolute gap reads the
predictor's level of gain over counting as well as its holding of its own windows; the relative gap below is printed
beside it.

**Printed beside it.** Each predictor's `M` with its window-sampling standard error
`sqrt(var_H / |H| + var_T / |T|)`; the relative gap `R_X = M_X / (b_P(H) − b_X(H))`, the gap as a share of the
predictor's gain over the pair table on H, with the paired `t` of `R_K − R_A` and `R_F − R_A` (the lead may stake it in
place of `M` before the freeze, section 9); `M` without the T windows that share a byte with another draw of the seed;
the shift `b(S) − b(H)` with S the `score400` windows; `b_P(H)`, `b_P(T)` and the byte table's, so P's and the byte
table's own gap is beside every predictor's (they have no training on windows and their gap is the windows' own
difference). F500 has no T and H export (section 9) and is not printed here.

## 4. The three relational rows

| | answer | by what proof or measurement |
|---|---|---|
| one thing or the set | The set. Every rule reads five seeds of a predictor paired with five seeds of arm (a), and its answer is about the predictor at its cell and recipe. Within a predictor each quantity is over a stated set: 1,077,623 IN bytes and the second-mention letters of 664 or so cells of 15,503 windows (KFAR, KHALF, KIN), 13,107,200 pairs (KCAL), one H of up to 24,000 windows and a T of 24,000 (KMEM). No answer is read from one predictor, one window or one name | by construction of the quantities in section 3 |
| which reader, kept or fresh | Each predictor's own read-out (its log-probabilities), kept; no reader is fitted. Each window is read from an empty context, a fresh context a window (K from `c0` after `r_reset`); the earlier mention lies at most 127 bytes back. The framed process, where arm (a)'s chart is handed to K through a fitted reader, is printed on seed 9 where it exists and not staked (section 9, what is not claimed) | by construction; gate C7 holds K's reset |
| the joint measured or not | KFAR measures the joint of the two shares in one quantity: K's far share against the far share of the mixture matched to K's share inside words. No other rule reads a joint. KHALF and KIN are read on the same files and are reported as two rules; no sentence of the results joins them, nor joins rows 5, 6 and 8, nor joins any answer to BEATQ-1's or BEATQ-2's | section 3.3; section 9, what is not claimed; the results' independent reader checks it |

## 5. Labels

- Every answer of the ten rules, whichever comes true, is **measured**, on this domain: the process K at the cell
  named in section 2 (its shape, rate and steps), with tables trained by descent on TinyStories-valid by KD's trainer,
  seeds 1 to 5, run by `kernel_rsn.wasm` at the sha256 its manifest names; arm (f) at 1,500 steps, seeds 1 to 5; arm
  (a) at 1,500 steps, seeds 1 to 5; trained and read on this session's machine (4-core x86-64; f64 in the kernel, f32
  files, f64 arithmetic in the instrument); on the scoring text (bytes 80,000,000 to 81,999,999 of TinyStories-train)
  and, for KMEM and FMEM, windows of TinyStories-valid; at the windows section 2 names. A LEVEL answer says the mean
  difference lies within twice its standard error at five seeds and does not say the two are alike.
- **Nothing here says the process reasons, or that it does not.** A result says where its bits are lost, on these
  weights, this text and these windows.
- A `-VOID` answer is measured as a fact about the run (which gate or floor, which number) and says nothing about the
  predictors. A `-NONE` answer is measured: both shares' upper bounds at or under one tenth.
- The identities `S(A) = 1` and `S(P) = 0`, the matched mixture's `λ = 1` at X = A and `λ = 0` at X = P, the zero of
  one-bin calibration error, the equal expectations of `ECE` and its null's when outcomes follow the predictor's own
  rows, the sign of `Q` for a predictor blurred over groups of positions (by concavity), and the propriety of the log
  score are **proved** and are gated, not measured. Goldstein's bound is a **proved** result cited.
- The power table is **measured** on a named made noise model (five normal seeds), not on any predictor. The 6/32 and
  0.625 of section 3.4 are **proved** for the stated binomial model. The counts of H in section 3.6 are a **wager**
  from a Poisson approximation; the instrument prints the count.
- Gate R8f: `|E[Q_j] − μ_j| ≤ ρ_j` is **proved** (Goldstein's bound, once for `ECE` and once for its null); its false
  red, about 6e-5, and its missed plant, about 3e-5, are a **wager** that the mean of 100 sets follows the normal law
  and, for the plant, that its `s_Q` is at or under `σ̄`; the group size and the numbers on mend 6's made rows (spread
  3 and 1, section 6.2) are **measured** there; whether the exploring A's real rows reach the bar at some `g` is
  **open** until the instrument prints it, and when they do not the gate is red before any staked read. The rounding bound
  `τ_s` of section 3.3 is **proved** for f32 storage of a made mixture.
- That a counted table of 5 bytes gives the same distribution wherever the 5 bytes before are the same, and so the
  zeros of gate T5-FAR, is **proved** by its construction (section 0). The identity `M − O = b(H) − b_−(T)` of gate
  T5-MEM is **proved**; its false red of about 3.2e-5 is a **wager** that the windows of T and H are read alike;
  that every window's own counts lower its bits (`b_−w(w) > b(w)`) is **measured** on seed 9 (24,000 of 24,000
  windows) and not proved. That the far rule's answer on a 5-byte reader is not fixed is **proved** by the two made
  readers of gate T5-FAR.
- That a denominator at four jackknife standard errors is at or under zero with chance under 3.2e-5 is a **wager**
  that the jackknife's error is the window-sampling error of the denominator; gate D4 shows the floor acting, not that
  wager.
- What the descriptions print is measured and carries no answer word.

## 6. Gates and their plants

Every gate runs on made inputs and on the exploring seed 9 (A's, K's, F1500's and T5's seed-9 files, all four
required before the staked run starts: section 9) before any read of seeds 1 to 5, and again in the staked run where it reads
the staked files (C1, C2, C3, C3b, C3k, C5a, C7, R5a, R6a, R-P, R8c, S1). A plant is caught when its gate is red. A
gate that does not convict its plant is a missing test, and the run does not start. Made inputs have stated seeds,
`default_rng(20261224 + 90 + i)` for the i-th made set listed (D1 `+ 91`, D2 `+ 92`, R5b `+ 94`, R8a and R8b
`+ 95`, C4 `+ 97`, D4 `+ 98`; R8f's groups and draws from `default_rng([20261224, 95, g, j])` and
`default_rng([20261224, 96, g, j])`, its row). Every array is cast to f64 before any arithmetic, in both instruments. Made five-seed sets vary as
`1 + 0.25 e_s` or add `σ e_s`, `e = (−1, −0.5, 0, 0.5, 1)`, so the standard error is not zero unless a gate means it to
be.

**6.1 Which gates each rule reads.** A rule's `-VOID` condition holds when any gate marked in its column is red. The
K rules read the gates on K's files and on A's; the F rules on F1500's and A's. C5b serves no rule: it voids F500's
printout alone.

| gate | KFAR, FFAR | KHALF, FHALF | KIN, FIN | KCAL, FCAL | KMEM, FMEM |
|---|---|---|---|---|---|
| C1, C2, C3, C4, C5a, C7, G-RULE, S1 | x | x | x | x | x |
| C3k (K rules only) | x | x | x | x | x |
| C3b | x | x | x | | x |
| R-P, R5a, R5b | x | x | x | | |
| R5c | x | x | | | |
| R5d, R5e, D1, D2, D6 | x | | | | |
| D3 | x | | | x | x |
| D4 | x | x | x | | |
| D5 | | x | x | | |
| R6a, R6b, R6c | | | | | x |
| T5-FAR | x | x | | | |
| T5-MEM | | | | | x |
| R8a, R8b, R8c, R8d, R8e, R8f | | | | x | |

**6.2 The gates.**

| gate | numeric criterion | the planted fault it must catch, by an error in what it breaks |
|---|---|---|
| C1 files | every file's sha256 equals its manifest's; each manifest's predictor, seed and steps equal its directory's; for K, the kernel module's sha256 equals e791058e986a1e0c1572e1c62f56e01abccba113240c402b84f004d1780317ec (or the module named with the cell in section 2) and the manifest's mode, `k`, `p_K`, `n`, rate, steps and its statement that each training window starts from `c0` equal the cell section 2 names, for every seed; the tables' or weights' sha256 of the 15 staked files (K, F1500, A, five seeds each) are distinct; the text's sha256 is the scoring text's or TinyStories-valid's (94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4); for every rule but T, `starts.u64` of X equals `starts.u64` of A of the same seed byte for byte; for every rule but `swap`, `win.u8` equals the text's bytes at each start; for `swap`, `win.u8` has sha256 4590f3c99aa33271f2051289db8684f4823377e52ec79f55c6163d8e380c8018 (the file section 0's third script writes), `starts.u64` has sha256 456e346880ebaa9d30020f5e63b18cf77f4450786f656a876cf5139a343ad5b7, and each window differs from the text's bytes at its start only at letters of the mentions that script replaces | one byte of a `logp.f32` flipped; a `swap` export whose windows are the unswapped text at the same starts; an F1500 seed-2 export in the seed-1 directory; a K export at another `n` than the one named; a K export trained at another rate than the one named; a stride export whose starts begin at byte 1 |
| C2 rows sum to one | every row of every full `logp.f32` and `logp64.f32`: `|Σ_v exp(logp) − 1| ≤ 2.0e-5` (BEATQ-1's bound for an f32 log-softmax, `295 u = 1.76e-5` rounded up, u = 2⁻²⁴; K's host forms the log-softmax in f64 and its only error is the f32 rounding of each logp, under that bound) | logits written in place of logp; one window's rows multiplied by 1.001 |
| C3 bits match the producer | on every predictor of seeds 1 to 5 and 9 that exports the file `score400/logp.f32`, the instrument's bits a character on `score400` equals the producer's printed four-decimal score (KD's host for K, the trainer for F) within `5.2e-5`; the target-only file equals the full file's target column bit for bit on each rule's first 64 windows | the row read as the distribution over byte p instead of p + 1 |
| C3k the kernel's own numbers | for K of every seed, RATCHET's replay `experiments/kindscope/beatq3_kreplay.mjs` instantiates the module by its sha256 in Node, loads the seed's tables file (its sha256 the manifest's) by the module's layout in CIRISHolon's kproc.rs file format, runs `r_reset`, `r_step` and `r_logits` on the first 64 `score400` windows, forms the log-softmax in f64, and every logp equals the export's within `4.8e-6` nats (C7's bound, twice the f32 rounding of a logp of up to 40 nats) | a copy of the tables with one entry of `W` changed after the export was written (the replay differs from the export) |
| C3b target on its window | on each target-only rule's first 64 windows, with rows `p = 0 .. 126` (so that `p + 1 + o` stays inside the 129-byte window), the mean bits read against `win[p + 1 + o]`, `o` in −1, 0, +1, is smallest at `o = 0` | a made copy of an export with each window's rows moved one row on |
| C4 identity floor | each rule run with A's files in the X slot (labelled A, A's null seed): the X slot and the A slot hold the same f64 array, the one the reader makes from A's f32 files, bit for bit; `|d_s| ≤ 1e-12` for every seed of every paired rule, `λ_s = 1`, `S_in(A) = S_far(A) = 1` within 1e-12, and KHALF and KIN count 5. P in the X slot is the instrument's own f64 array of P, the one every floor uses, bit for bit, never a file (as section 3.3 takes the mixture at `λ = 0`): `S_in = S_far = 0` within 1e-12, `λ_s = 0` and KFAR-NONE. The five seeds of C4 are made: on the exploring seed, A's seed-9 files taken five times (both slots) and P's array; on made inputs, a made A written as f32 files and a made P array in f64 (`default_rng(20261224 + 97)`). Mend 3 formed it: with P's array in the X slot `S_in = S_far = 0.0` and `λ = 0.0` exactly; with P written as an f32 file and read back, `S_in = 9.5e-12`, `S_far = 6.4e-8` and `λ = 5.7e-12` (the independent read 2 measured 1.3e-8 and 3e-10 on the real table), red at 1e-12, which is why P is never a file here (such a file would need the bound `c_max 2⁻²⁴ / D_in` on `S_in` and `2 c_max 2⁻²⁴ / D_far` on `S_far`, 5.3e-7 and 2.1e-4 on the made data); A's files in both slots give `S − 1 = 0.0` and `λ = 1.0` | one plant a rule, each an error in one slot: FAR, the X slot's `F` formed without the bin matching while the A slot's keeps it; HALF, the X slot's two denominators multiplied by 1.01 (`S_in(A) = S_far(A) = 0.990`, 9.9e-3 from 1, measured on the made data); IN, the X slot's class map taken at index `j + 1`; CAL, the X slot's null drawn with the seed formula of another code; MEM, the X slot's `b(T)` formed over windows 1 to 23,999, window 0 dropped (`d_s = 2.2e-7` on the made data; the independent read 2 showed that a cyclic shift of draw indices leaves `b(T)` within 4.4e-16, so that plant was replaced) |
| C5a the staked predictors learned | every K and F1500 file of seeds 1 to 5 and 9 reads under 4.4466 bits a character on the stride windows (the byte table counted on TinyStories-valid reads 4.446643 there, section 0) | an export of uniform rows (8 bits a character) offered as K |
| C5b F500 learned (printout only) | every F500 file reads under 4.4466 on the stride windows; when red, F500's printout is withheld and no rule reads VOID | an export of uniform rows offered as F500 |
| C7 a fresh reader a window | on the `score400/logp.f32` (400 windows) of every predictor that exports the file, and on the stride rule's `logp64.f32` (the first 64 stride windows, the only stride windows with full rows) of every predictor that exports the file, for every pair of windows of one file with the same first byte, row 0's 256 log-probabilities agree within `4.8e-6` nats (twice the f32 rounding of a logp of up to 40 nats, `2 × 40 × 2⁻²⁴`) | a made K export whose chart is carried from the end of window `w − 1` into window `w` (row 0 then depends on the window before) |
| R-P the floor | the instrument's P, formed from TinyStories-valid, reads 3.311155 bits a character on the predicted bytes of the stride windows within 1e-6 and 3.311175 on the scoring text as one stream within 1e-6 (section 0's counts) | P counted on the scoring text in place of TinyStories-valid (it reads lower); P counted without the half (a pair never seen gives an infinite cost) |
| R5a classes partition | the four classes, each formed from its own definition, are disjoint, sum to N × 128, and on the stride windows count 1,077,623, 355,348, 61,614 and 489,799 exactly | IN formed with the mention letters left in (IN and MN overlap, and IN counts 1,123,946, BEATQ-1's inside class, not 1,077,623) |
| R5b mention finder | BEATQ-1's made text of 40 windows with planted names (first and second mentions, a name cut at the window's end, a name at index 0, a partial earlier occurrence): the counts of first and second mentions and their letters equal the planted counts; on the stride windows the second mentions by distance count 844, 1,546 and 906 | a finder that counts a token ending at index 128 as whole |
| R5c matching | BEATQ-1's two made target files on the stride windows' real mentions. First: every first-mention letter costs `1 + k` bits and every second-mention letter `k`, `k` its bin: `|F − 1| ≤ 1e-6`. Second: every mention letter costs 1 bit for the four commonest names and 4 for every other: `|F| ≤ 1e-6` and every one of the 200 shuffles gives `|F| ≤ 1e-6` (f32 bound 9.5e-7, BEATQ-1 section 6) | `F` without the bin matching; `F` without the name matching (the second file reads −0.0376) |
| D1 a made speller and a made carrier | five made seed sets of target files on the stride windows, P, A and X each costed by class. P costs 3 bits on IN, 4 on ST and OT, 3.5 on every MN letter (first, second and neither); A costs 1.5 on IN, 2.5 on ST and OT, 3 on first-mention and neither-mention letters and 1 on second-mention letters (`F_A = 2`, `F_P = 0`, `D_far = 2` with `se = 0`, `D_in = 1.5`; these files are written in f32 like every target file). The speller X equals A on IN, ST, OT, first- and neither-mention letters and costs on a second-mention letter its first-mention cost less `2 x_s`, `x_s = 0.1 + 0.05 e_s`: `S_in = 1`, `λ_s = 1`, `S_far(M) = 1`, `S_far = x_s`, `d_s = 0.9 − 0.05 e_s`, `t = 50.9`, INSIDE. The carrier X costs on IN P's cost less `x_s` of P's less A's (`3 − 1.5 x_s`) and A's cost on every other byte (ST, OT, and every mention letter): `S_in = x_s`, `S_far = 1`; the matched `λ_s` are 0.0292 to 0.0923, `S_far(M)` 0.0833 to 0.2309, `d_s` from −0.9167 to −0.7691, `t = −32.25`, FAR | `d_s` formed as `S_far(X) − S_far(M)` (the speller reads FAR) |
| D2 a made name prior | P and A as D1 (f32 files); X is formed by the instrument in f64 from those A and P files as the mixture `M_λs` at every byte (`λ_s = 0.5 (1 + 0.25 e_s)`), with every letter of every mention (first, second, neither) costing `δ_s = 0.5 (1 + 0.25 e_s)` bits more, and written as an f32 target file. In exact arithmetic `F_X = F_M` and `S_in(X) = S_in(M)`, so `d_s = 0`; the gate requires `|d_s| ≤ τ_s` on every seed, `τ_s` the rounding bound of section 3.3 (4.88e-7 to 4.54e-7 here, `c_max` 3.667 to 3.793 bits, `r_s` 0.924 to 0.758; the five `|d_s|` are 2.7e-9 to 7.8e-8, at most 0.171 of `τ_s`, and the rule step on them would read `t = 2.70`, so the word LEVEL is not the criterion; mend 3's computation, reproducing the independent read 2). On the raw share of second-mention letters `(3.5 − b2) / 2.5` in place of `S_far`, `d_s = δ_s / 2.5 = 0.2 (1 + 0.25 e_s)`, `t = 11.31`, INSIDE, and every `|d_s|` (0.15 to 0.25) is 3.07e5 times `τ_s` or more | `S_far` formed from the raw mean bits of second-mention letters in place of `F` (the name prior reads `|d_s|` far over `τ_s`, and INSIDE) |
| D3 zero spread | five identical made seeds with `d_s = 0` return LEVEL; five with `d_s = 0.3` return the positive side (INSIDE, OVER, MORE) | the rule step without the `SE = 0` branch (`t` is not finite and the rule reads VOID on a set that is not void) |
| D4 small denominator | the made costs enter the instrument as f64 arrays of bits after the file reader (the reader is held by C1 to C3); every case is formed in memory, so the sums are exact where the costs are equal: made A whose second-mention costs give `D_far` equal to 3 jackknife standard errors on one seed (the jackknife computed by the instrument on made per-group costs) reads VOID; at 5 standard errors on every seed it reads an answer that is not VOID; made A whose mention costs are copies of P's array (`D_far = 0` and `se = 0` exactly) reads VOID; made A whose IN costs are copies of P's array (`D_in = 0`, `se = 0` exactly) reads KIN-VOID; made A whose mention letters cost 1.0 bit (the four commonest names) and 4.0 bits (every other name) as f64 values (`F_A = 0` and every shuffle 0 exactly, so `F_A` is not over its null's 95th percentile) reads KFAR-VOID and KHALF-VOID; the same made A against a made P that costs 3.0 bits on IN, 4.0 on ST and OT, 3.5 on a first-mention letter and 4.0 on a second-mention letter (`F_P = −0.5`, `D_far = 0.5`, `D_in = 1.5`, both denominators over their floors, `F_A = 0` not over its null's 95th percentile), with A's array in the X slot on five made seeds, reads KFAR-VOID and KHALF-VOID by the second floor alone (mend 4 formed it on the stride windows' real classes and mentions, 11,942 first and 3,296 second mentions: `F_A = 0.0`, `F_P = −0.5000000000000004`, `D_far = 0.5000000000000004` with `se = 8.9e-15`, `D_in = 1.5` with `se = 0.0`, the largest `|F|` over 200 shuffles 0.0 and their 95th percentile 0.0). A zero denominator with `se = 0` passes `D ≥ 4 se` (0 ≥ 0) and gives a share that is not a finite number (0/0 or ±∞), so the rule reads VOID by the non-finite clause; the floor is `D ≥ 4 se`, unchanged. Mend 3 formed the three exact cases on the stride windows' real classes and mentions: `D_far = 0.0`, `se = 0.0`, share NaN; `D_in = 0.0`, `se = 0.0`, share ∞; `F_A = 0.0` and the largest `|F|` over 20 shuffles 0.0 (through an f32 file the same costs give `F_A = −1.3e-15`, the independent read 2's case) | two plants, apart: the floor test removed (the 3-standard-error case is formed from a small denominator and reads an answer); the shuffle floor removed (the `D_far = 0.5` case reads KFAR-LEVEL and KHALF-MOST, `S_in = S_far = 1.0`, mend 4's computation) |
| D5 the half edge | made per-seed shares (0.5, 0.5, 0.9, 0.9, 0.9), where 0.5 is exactly representable, give `n = 5`, MOST; (0.1, 0.2, 0.3, 0.4, 0.45) give `n = 0`, LESS; (0.6, 0.7, 0.2, 0.3, 0.4) give `n = 2`, SPLIT; the same for KIN's count | the count taken with `> 1/2` in place of `≥ 1/2` (the first set reads `n = 3`, SPLIT) |
| D6 the NONE test | five made X seeds with `S_in = S_far = 0.02 + 0.01 e_s` read NONE; with `S_in = 0.2 + 0.01 e_s` and `S_far = 0.02 + 0.01 e_s` they read a word that is not NONE | the NONE test removed (the first set reads LEVEL or a side) |
| R5d carried plant, far | on the exploring A's stride target file (seed 9, BEATQ-1's export), made X files for five made seeds: every row that predicts a second-mention letter replaced by `log(λ_s exp(logp_A) + (1 − λ_s) exp(logp_P))`, `λ_s = 0.5 (1 + 0.25 e_s)`, every other row A's; the A slot is the exploring A's file for every made seed. The rule, through the file reader, the classes, the cells, the floors, the matched mixture and `t`, returns INSIDE (`S_in(X) = 1`, so `λ_s = 1`, the mixture is A bit for bit and `d_s = 1 − S_far(X_s) > 0`); the rows of IN bytes mixed in place of second-mention rows, FAR; X equal to A (A's own file in the X slot), LEVEL, through `S_in(X) = 1`, `λ_s = 1`, the mixture taken as A bit for bit (section 3.3) and so `d_s = 0` exactly on every seed. Run again with K's seed-9 and F1500's seed-9 stride files as the base (M-PLANT-OBS, on each predictor's own carrier), a saving planted from the base's own rows: five made X files, the base with the target probability of every row that predicts a second-mention letter replaced by `(1 − w_s) p_base + w_s` (R6c's form), `w_s = 0.05 (1 + 0.25 e_s)`, every other row the base's; A slot the exploring A. This lowers the bits of every second-mention letter and of no other byte, so `S_in` and `λ_s` do not move and `S_far` rises from the base's on every made seed, whatever the base's own far share is beside A's; the five differences `d(base) − d_s(planted) = S_far(planted) − S_far(base)` read the positive side by the rule step (`t` about 11.3 when the rise is linear in `w_s`, `1 / (0.25 × 0.35355)`) | the rule's shares read from the A slot for both (every set reads LEVEL) |
| R5e the mixture reads level | on the exploring A's and P's stride files, the mixture `M_λ` at every byte, `λ_s = 0.4 (1 + 0.25 e_s)`, formed by the instrument in f64 and written as an f32 target file, offered as X: every `|d_s| ≤ τ_s`, the rounding bound of section 3.3 computed from that file (the word LEVEL is not the criterion: `t` is a ratio of two rounding-size numbers and leaves `[−2, 2]` on correct made files); the instrument prints the `λ` at which `S_in(M_λ)` is largest, and the gate requires it at or over 0.5, so that `λ_s ≤ 0.5` is on the rising side | the matched `λ` taken as the largest `λ` with `S_in(M_λ) ≥ S_in(X)` (on a share that rises to 1 the largest such `λ` is 1, the reference is A, and `d_s = 1 − S_far(M_λs)`, far over `τ_s`) |
| R6a the drawn windows | for F1500 of every seed, `train:SEED:0:24000/starts.u64` equals A's of the same seed (BEATQ-1's port of SplitMix64 recomputes arm (a)'s stream, key "windows"); for K, its starts equal the same port run on key "kd windows" by the same sampler (every fourth draw index at 6,000 steps); every H start `h` satisfies `h ≥ d + 385` or `h + 129 ≤ d` for each of arm (a)'s starts `d`, and `h ≥ d' + 129` or `h + 129 ≤ d'` for each of K's starts `d'`; H is the same list in A's, K's and F1500's directory of the seed | BEATQ-1's held-out list (built at 129 bytes from arm (a)'s starts alone) offered as F1500's H (some of its starts lie within 385 bytes after a draw); a K export whose draws come from key "windows" (its starts differ from the replay) |
| R6b planted memoriser | on a copy of the exploring A's T file with each target probability replaced by `(1 − w) p + w` (`w = 0.05`), the instrument's `M` rises by the bits the made file itself loses on T, within 1e-9 | T and H swapped in the instrument |
| R6c carried plant, memory | made X slots for five made seeds from the exploring A's T and H files, T's target probabilities replaced by `(1 − w_s) p + w_s`, `w_s = 0.05 (1 + 0.25 e_s)`, H unchanged; A slot the exploring A. The rule returns MORE; H changed in place of T, LESS; X equal to A, LEVEL. Run again with K's and F1500's seed-9 T and H files as the base: the five differences `M(planted) − M(base)` read the positive side by the rule step | `M` formed as `b(T) − b(H)` (the plant reads LESS) |
| R8a calibrated made predictor | 20 made sets, the exploring A's `score400` probabilities with outcomes drawn from them: at least 15 of 20 read under their null's 95th percentile (fewer than 15 has chance 0.0003 if the instrument is right) | the outcome read at `win[p]` instead of `win[p + 1]` |
| R8b planted temperature | the same made outcomes with the probabilities at temperature 1.5 (logp / 1.5, normalised): all 20 read over their null's 95th percentile | an ECE over one bin (it reads zero for every predictor) |
| R8c null expectation | on every predictor, `|N̄_X − E0| ≤ 4 s / √200 + (1/51,200) Σ_k (Σ_pos E|X − q_k|³) / v_k`, `s` the null draws' standard deviation, `E|X − q|³ = q (1 − q) (q² + (1 − q)²)` for a position's Bernoulli outcome, the sum over the bins with `v_k > 0` only (an empty bin adds nothing to `ECE`, `N̄` or `E0`). Derived: four standard errors of a mean of 200 draws (false red about 6e-5 under the normal law) plus Goldstein's bound for each bin (BEATQ-1 gate R8c) | the null drawn from the uniform law over 256 bytes |
| R8d carried plant, calibration | made X slots from the exploring A's `score400` logp: `logp κ_s`, normalised again, with `κ_s = 4 (1 + 0.1 e_s)` and, separately, `κ_s = (1/4)(1 + 0.1 e_s)`; A slot the exploring A; outcomes the text's bytes; the X slot's null drawn from its own rows. Each direction returns OVER; swapped, UNDER; X equal to A (A's file in the X slot, its null drawn with A's own code 0 and seed, so the same 200 draws), LEVEL, through `d_s = 0` exactly on every seed. Run again with K's and F1500's seed-9 `score400` files as the base: in each direction the five differences `Q(planted) − Q(base)` read the positive side by the rule step. A second made pair holds the null apart: on the `score400` positions, the X slot a made predictor whose every row is uniform over the 256 bytes (every pair in bin 0, so its `ECE` and every null draw are 0 exactly), the A slot the floor P's rows; for made seed `s = 11 .. 15` each slot's outcomes drawn from its own rows by section 3.5's draw rule with `u` from `default_rng([20261224, 95, code, s])` and its null from `default_rng(20261224 + 1000 × code + s)`, codes 8 for the uniform rows and 5 for P. Both are calibrated by construction, so `E[d_s] = 0` exactly, and since each slot's outcomes follow the null's own law, `Var(Q) = (1 + 1/200) σ²` with `σ²` the variance of one null draw. The criterion is `|m| ≤ 4 sqrt((s̄_X² + s̄_A²) (1 + 1/200) / 5)`, `s̄` a slot's mean over the five made seeds of its 200 null draws' standard deviation (four standard errors of the mean of five; a false red about 6e-5 under the normal law); not the word LEVEL, which on independent noise is red with chance 0.1161. Computed by mend 2 on the scoring text (no model): `|m| = 0.00118` against the bound 0.00419 | two plants, apart: (i) the sign of `d_s` flipped alone (each direction reads UNDER); (ii) `Q` formed without the null, raw `ECE`: on the second pair `m` is then minus P's mean raw `ECE`, `E0_P = 0.00912` in expectation and 0.00788 on mend 2's made outcomes, against the bound 0.00419 (the expected `m` is 8.7 of its standard errors, the bound 4.0), so it is red |
| R8e the draw on a short row | BEATQ-1's gate R8e: on a made copy of the exploring A's rows shifted by `ln(1 − 2.0e-5)` with every `u = 1 − 1e-6`, each instrument draws a byte at every position, the byte of section 3.5's rule on the normalised row, and the two instruments agree | the draw taken on the unnormalised row |
| R8f a blurred calibrated predictor | 100 made sets on the exploring A's `score400` rows, normalised as in section 3.5. Set `j` (0 to 99) at group size `g`: the 51,200 positions permuted by `default_rng([20261224, 95, g, j]).permutation(51200)`, each run of `g` consecutive positions in that order one group, every row of a group replaced by the group's mean row; the outcomes drawn from A's own unblurred rows and the null's 200 draws from the blurred rows, by section 3.5's draw rule, `u` from `default_rng([20261224, 96, g, j])` (its first 51,200 values for the outcomes, then 200 × 51,200 for the null). **Fixed from each set's rows before any outcome is drawn.** The rows of a group share one blurred row, so each byte lies in one bin across the group and the expected bin sums agree exactly; the miscount in bin `k` is a sum of independent centred terms, of variance `V_r,k = Σ_pos r_k (1 − r_k)` for the outcomes and `V_q,k = Σ_pos q_k (1 − q_k)` for a null draw, `r_k` the unblurred row's mass on the bytes of bin `k` at a position and `q_k` the blurred row's. For each set the instrument forms the predicted shift `μ_j = (1/51,200) Σ_k sqrt(2/π) (sqrt(V_r,k) − sqrt(V_q,k))`, at or under 0 by concavity (section 0); the remainder `ρ_j = (1/51,200) Σ_k (Σ_pos E|X − r_k|³ / V_r,k + Σ_pos E|X − q_k|³ / V_q,k)` over the bins with nonzero variance, `E|X − p|³ = p (1 − p) (p² + (1 − p)²)` (Goldstein's bound in gate R8c's form, once for `ECE` and once for the null), so that `|E[Q_j] − μ_j| ≤ ρ_j` (proved); and the predicted standard deviation `σ_j = (1/51,200) sqrt(W_r + W_q / 200)`, `W = Σ_{k,l} (2/π) s_k s_l (c_kl arcsin c_kl + sqrt(1 − c_kl²) − 1)`, the variance of `Σ_k |S_k|` for normal `S` with the outcomes' multinomial covariance `C_kl = Σ_pos (δ_kl r_k − r_k r_l)` (with `q` for the null), `s_k = sqrt(C_kk)`, `c_kl = C_kl / (s_k s_l)`, over the bins with `s_k > 0`. Every term of `W` is at or over 0, so `σ_j` is at or over the form that treats the bins as independent, `sqrt((1 − 2/π) Σ_k (V_r,k + V_q,k / 200)) / 51,200`. The group size is the smallest `g` of 2, 4, 8, 16, 32, 64, 128 and 256 with `|μ̄| − ρ̄ ≥ 8 σ̄ / 10`, where `μ̄` and `ρ̄` are means over the 100 sets and `σ̄` the root mean square of `σ_j`; the instrument prints `g`, `μ̄`, `ρ̄` and `σ̄ / 10` at every `g` it tried. When no `g` reaches it the gate is red ("no power on these rows"), decided from the rows alone before any outcome is drawn; it then runs on seed 9 before any staked read, the run does not start (section 6) and the rows go to the research lead. **The criterion.** Green when `|Q̄ − μ̄| ≤ 4 s_Q / 10 + ρ̄`, `Q̄` and `s_Q` the mean and standard deviation of the 100 values of `Q`; red otherwise. On a correct instrument `E[Q̄]` lies within `ρ̄` of `μ̄`, so a false red needs a mean of 100 sets more than 4 of its standard errors from its expectation, about 6e-5 under the normal law. The results print the 100 values of `Q`, `Q̄`, `s_Q`, `g`, `μ̄`, `ρ̄` and `σ̄`. **Formed by mend 6 on made rows** (the shapes of the independent read 5): 51,200 rows of 256, logits `spread × default_rng(20261224 + 95).standard_normal((51200, 256))`, log-softmax in f64, written as f32 natural logs, read back and each row divided by its f64 sum; sets, groups and draws as above. At spread 3: at `g` = 8, `μ̄ = −1.1305e-3`, `ρ̄ = 1.307e-4`, `σ̄ / 10 = 1.562e-4`, 6.40 short of 8 (at `g` = 2 and 4 the independent-bins form alone gives 4.5 and 6.4 on two sets, and `σ_j` is at or over it); at `g` = 16, `μ̄ = −8.339e-4`, `ρ̄ = 8.79e-5`, `σ̄ / 10 = 6.60e-5`, 11.3, so `g` = 16. The correct instrument read `Q̄ = −8.062e-4`, `s_Q = 6.96e-4` (against `σ̄ = 6.60e-4`): `|Q̄ − μ̄| = 2.77e-5` against `4 s_Q / 10 + ρ̄ = 3.665e-4`, green (0.40 of its standard errors from `μ̄`); 84 of the 100 read `Q < 0`. At spread 1 every row's largest probability lies under 0.05 at nearly every position, nearly every pair sits in bin 0, and `|μ̄|` is under `ρ̄` at every `g` (at `g` = 2, `1.3e-5` against `1.2e-4`, three sets): no `g` reaches the bar and the gate reads red, "no power", from the rows alone; on such rows the correct instrument and the plant cannot be told apart (the independent read 5, 18 of 30 for both), so no criterion convicts the plant there. Mend 5's shares 0.95 and 0.544, and its chances 2.73e-12 and 1.72e-5, belonged to mend 4's made rows, whose construction the text did not state; they are withdrawn with the fixed count. Each null draw is 51,200 draws of one byte and a count of bins, the bins' sums of `P` being fixed for a set, so the 100 sets stay within the instruments' line of section 9 | each null draw takes its outcomes from A's unblurred rows and keeps the blurred rows' sums and bins: its null has the law of `ECE` itself, so its `E[Q] = 0` and its predicted shift is 0; with `|μ̄| − ρ̄ ≥ 8 σ̄ / 10`, the plant's `Q̄` misses red only when it lies about 4 of its standard errors from 0 toward `μ̄` (about 3e-5 under the normal law when its `s_Q` is at or under `σ̄`). On mend 6's made rows at spread 3, `g` = 16: the plant read `Q̄ = 1.45e-5`, `s_Q = 6.96e-4`, `|Q̄ − μ̄| = 8.484e-4` against `3.662e-4`, red (61 of the 100 read `Q < 0`) |
| G-RULE the rule step | every plant of section 10, entered as per-seed values and run through the instrument's own pairing, sign, `t`, count, NONE test and answer code, returns the answer it must; a set with one gate red returns the `-VOID` word; a set with one value NaN and one with an infinity each return the `-VOID` word | KCAL's `d_s` taken as `Q_A − Q_K` (P-KCAL-UP reads UNDER) |
| S1 two instruments | the second instrument (section 7) agrees on every per-predictor number: class means, `F`, every share, denominator and `se`, `λ_s` and the matched mixture's shares, `M`, `R`, `ECE`, `N̄`, `E0` within 1e-8 absolute; the null's 95th percentile within 1e-6; every class, cell, mention and H count exactly | the second instrument fed the exploring seed's files for one predictor (the counts agree and the bits do not) |
| T5-FAR a real predictor that carries nothing from more than 5 bytes back | on T5's stride and `swap` exports (target-only f32 natural logs, the first 64 windows full): (a) in every deep cell, a pair (name, index in the name `i ≥ 5`) holding letters of first and of second mentions (93 cells and 248 second-mention letters on the scoring text, counted by mend 3 from the text alone), every letter has the same target value, bit for bit (a letter at `i ≥ 5` reads only letters of its own name, so its distribution is the same at every mention); (b) every kept second-mention letter of the swap whose 5 bytes before it in the window (cut at the window's first byte) the swap leaves unchanged (10,811 of the 11,858 kept letters, counted by mend 3) has the same target value in the swap export as in the stride export at the same window and index, bit for bit; so `F` over the deep cells matched by index in the name and the swap's cost `G` over those letters are 0, the known answer of a reader of 5 bytes; (c) the instrument's own count of T5 (formed from TinyStories-valid at arm (a)'s seed-9 starts by section 0's rule) gives every target log-probability of the first 64 windows of each rule within `4.8e-6` nats of the export (C7's bound). Why no answer of KFAR is gated: under the matched-mixture contrast the far rule's answer on a 5-byte reader is not fixed by its construction. Mend 3 formed it on D1's made P and A with a made 5-byte reader (A's costs off the names, one cost a (name, index) at `i ≥ 5`, and at `i < 5` a cost set by the bytes before the name, which differ between a first and a second mention): with those letters costing 3 bits at both, `S_in = 1`, `λ = 1`, `S_far(X) = 0`, `d = 1.0000`, INSIDE; with 4 bits at a first mention and 0.5 at a second, `S_far(X) = 1.7246`, `d = −0.7246`, FAR; KFAR-NONE needs both shares' upper bounds at or under 0.1 and fails on any reader with `S_in` over 0.1. So the gate reads only the two zeros that are fixed. Mend 3 formed (a), (b) and the plants on a real 5-byte table (counted on arm (a)'s seed-9 draws) read on made windows, the stride and swap rules applied to bytes 3,072,000 to 5,071,999 of TinyStories-valid in place of the scoring text: 77 deep cells, largest spread in a cell 0.0; 11,560 kept letters, largest difference 0.0 nats (the means themselves are not the criterion: `F` over the deep cells read −4.6e-17 from summation order, so the gate compares values, not means) | three plants, each red: (i) a made X from T5's stride export with the target probability of every second-mention letter replaced by `(1 − w) p + w`, `w = 0.05` (a reader of the earlier mention; largest spread in a deep cell 16.4 nats on the made windows); (ii) the swap export compared with the stride export one window on (largest difference 30.2 nats); (iii) T5's stride export with the kept letters raised by the same `w` (a reader of the earlier mention, which the swap removes; largest difference 27.2 nats); and for (c), the table counted on the first 3,072,000 bytes of TinyStories-valid offered as T5 (its log-probabilities differ from the instrument's count) |
| T5-MEM a real predictor that holds its training windows | on T5's exports `train:9:0:24000` (the windows T5 counted) and `list:H3.s9`: `M(T5) = b(H) − b(T) ≥ O − 4 se_D`. `O` is the mean over the windows `w` of T of `b_−w(w) − b(w)`, `b_−w` the window's mean bits under T5 with that window's own counts taken out of every level (`n(s, x)`, `n(s)` and `u(s)`, formed by the instrument from its own count, exactly), and `se_D = sqrt(var_H / |H| + var_T− / |T|)` over the window means of H under T5 and of T under the counts with each window's own taken out. Derived: `M − O = b(H) − b_−(T)` is an identity, and both terms are reads of a table that did not count the window read, so under windows of T and H drawn alike its expectation is zero and four of its standard errors give a false red of about 3.2e-5 under the normal law (a **wager**, as for the denominators); a window of T that shares bytes with another draw of the seed (about a quarter of them: `1 − e^{−2 × 128 × 24,000 / 19,447,282} = 0.27`) still has part of its text counted after its own counts are taken out, which lowers `b_−(T)` in expectation and moves `M` up, away from the floor. Also (c) of T5-FAR on the first 64 windows of T and of H. Mend 3 formed it on seed 9 with H built against arm (a)'s draws alone (K's draws were not fixed until mend 5 named K's cell: at 6,000 steps they are the 96,000 draws of stream "kd windows", all of which H excludes, section 3.6): `M = 0.1777`, `O = 0.1543`, `se_D = 0.0027`, floor 0.1434; `b_−w(w) − b(w)` over zero on 24,000 of 24,000 windows (least 0.0004), measured, not proved (taking a window's counts out can raise a place's probability where the window holds another byte after the same context) | `M` formed as `b(T) − b(H)` (reads −0.1777 on seed 9, under the floor 0.1434); the table counted on the first 3,072,000 bytes offered as T5 (red by (c)) |

Reads of seeds 1 to 5 are counted (G-SECOND-READ) in one log across BEATQ-1 and BEATQ-3: the instrument appends one
line to `experiments/kindscope/beatq1_reads.jsonl`, BEATQ-1's log, for each file it opens, each line naming the plan
(`"plan": "BEATQ-3"`); the staked run opens each once, and the second instrument once more for S1. The results print
the count of each plan's lines and of the files both plans opened.

## 7. The second instrument

A separate author, started outside the repository, builds `experiments/kindscope/beatq3_b.py` from the sheet
`experiments/kindscope/beatq3_sheet.md`. The sheet holds no value and states no rule under test: no bar, no answer word,
no `t`, no floor's factor, no expected value. It holds:

- **Arithmetic.** Every array cast to f64 before any arithmetic.
- **File formats.** `manifest.json` fields; `win.u8`; `starts.u64`; full `logp.f32` and `logp64.f32`; the target-only
  form; the directory layout for K, F1500, F500, A16 and A; the window rules, `swap` and `list:H3` included.
- **Quantities, as formulas.** Bits of a prediction; the names and the list; tokens, whole tokens, first and second
  mentions and a second mention's distance; the four classes IN, ST, MN, OT; the (name, bin) cells and `F`, at
  sixteen-index and eight-index bins and in the three distance bins; the floor P and the byte table from
  TinyStories-valid; the class means and the shares `S_in`, `S_st`, `S_ot`, `S_far`, `S_raw2`; the 20 jackknife groups,
  each denominator's `se` and each share's; the label shuffle of `F`; the mixture `M_λ` of A and P in probability and
  the matched `λ` by its rule (1, 0, or the smallest `λ` by bisection to `1e-13`), with the mixture's shares; the swap's
  `G`; the H3 list's construction from the two draw streams; the window-mean bits of a set, `M`, its window-sampling
  error and `R`; the normalisation of each row; `ECE` over all outcomes with twenty bins; `ECE_top` with fifteen; the
  null's draw rule and seeds; `N̄`, `E0` and `Q`.
- **Streams.** A training stream's seed is `seed · 2³² + key`, `key` the sum of the bytes of its name ("windows",
  "kd windows", "kd held out"); SplitMix64: the state adds `0x9e3779b97f4a7c15`, then `z = (z ⊕ (z ≫ 30)) ·
  0xbf58476d1ce4e5b9`, `z = (z ⊕ (z ≫ 27)) · 0x94d049bb133111eb`, `z ⊕ (z ≫ 31)`, all mod 2⁶⁴; `below(n)` is the high
  64 bits of the 128-bit product of the next draw and `n`; a draw of arm (a)'s stream is the start
  `below(len − 4 × 129)` and its 129 bytes (CIRISHolon holon-reason-train's rng.rs and `train::draw_full`, rng.rs last changed at
  6eb8df140cf951ccee296ad64f9c1291c33f24d7 on branch claude/reason-tier-537). T, H and gate R6a rest on it.
- **The counted table T5.** Section 0's back-off rule, counted on windows from place 1 with contexts inside the window,
  read with the context cut at the window's first byte, `n(s)` the sum of `n(s, x)` over `x` and `u(s)` the count of
  different bytes counted after `s`; its count with one window's own counts taken out of `n(s, x)`,
  `n(s)` and `u(s)` at every level; the deep cells (name, index in the name `i ≥ 5`) and the kept letters with 5 bytes
  before them unchanged by the swap.
- **Parameters.** Seeds 1 to 5 and 9; the null codes 0, 2, 3, 4, 5, 6, 7, 8; 200 draws; the seeds 20261224,
  `20261224 + 93`, `20261224 + 96`, `20261224 + 1000 × code + seed` and `[20261224, 95, code, s]`; the order of the swap's
  draws and of the label shuffle's (section 2 and section 3.3); `numpy.percentile(values, 95)`; the bin edges; the stream keys "windows" and
  "kd windows".
- **Output names.** One JSON file keyed `<pred>.s<seed>` (`pred` in `K`, `F1500`, `F500`, `A16`, `A`, and `P` and
  `B1` without a seed), with the fields `bits_score400`, `bits_stride`, `class_bits.{IN,ST,MN,OT,first,second}`,
  `class_counts`, `cell_counts`, `F`, `F_bin8`, `F_dist.{1-19,20-63,64-127}`, `F_raw2`, `F_null_mean`, `F_null_p95`,
  `S_in`, `S_in_se`, `S_st`, `S_ot`, `S_far`, `S_far_se`, `S_raw2`, `D_in`, `D_in_se`, `D_far`, `D_far_se`, `lambda`,
  `S_in_M`, `S_far_M`, `G`, `H_count`, `T5_deep_spread`, `T5_swap_diff`, `T5_replay_diff`, `T5_O`, `T5_se_D`, `bits_T`, `bits_H`, `M`, `M_se`, `R`, `ece_all`, `ece_top`, `null_mean`,
  `null_p95`, `E0`, `Q`.

The pairing, `t`, the counts `n` and `i`, the NONE test, the floor tests and the answers are formed by the first
instrument alone from these numbers, once S1 holds; gate G-RULE checks that step.

## 8. Lessons that apply

| misfit | what it says | what in this plan stops it |
|---|---|---|
| M-PLANT-OBS | plant on this carrier before reporting absence | R5d, R6c and R8d carry a difference of known sign through the file reader, the classes and cells, the floors, the matched mixture, the null and `t` on the exploring seed's real files, A's and also K's and F1500's own seed-9 files as the base, and the rule must return each side and LEVEL; the staked run does not start without K's and F1500's seed-9 exports. D1, D2 and D6 do it on made files built to separate the speller from the carrier, the share on `F` from the raw share, and NONE from LEVEL. K and F export no state RATCHET reads, so no plant here is one state below the read-out; that is said, not hidden. T5-FAR and T5-MEM read a real predictor whose two answers are known by its construction (nothing from more than 5 bytes back; its training windows counted), so the far quantities and `M` are checked on a carrier that is not made data |
| H-PLANT-BY-CONSTRUCTION | a plant put where the rule reads it recovers itself | the carried plants mix whole distributions at a class of rows (or, on K's and F1500's bases, raise the target probability of that class of rows) and pass through the cells, the jackknife floor, the matched mixture and the null; section 10's plants are rule-step checks (G-RULE) and are named so |
| M-ONE-MODEL-DELTA | beating one baseline earns "beats that baseline" | every answer is "K (or F) against arm (a)"; the floor P only scales the shares and enters the matched mixture |
| H-POWER | a null at the real sample size must return the other outcome | the power table; the carried plants and G-RULE show each rule returning each answer at n = 5; D3 holds the zero-spread case; the rotated null (A of seed `s + 1` against A of seed `s`) is run at the real five seeds and printed beside KFAR and FFAR (gated it would void a correct run with chance 0.1161; for CAL and MEM a cyclic rotation telescopes to `m = 0` exactly and says nothing, so it is not run there); MEM prints its window-sampling error |
| M-BASE-RATE-OMITTED | an accuracy carries its base rate | every share is against P, the counting floor, and A; P's and the byte table's `Q`, `N̄`, `M` and `R` printed beside every predictor's; class counts and shares printed; `F`'s label-shuffle null, which also floors the far rules; every `t` with its sign-flip p |
| M-FLOOR-UNSTAKED | every difference has an identity floor | gate C4, with `S(A) = 1`, `S(P) = 0`, `λ = 1` at A, `λ = 0` and NONE at P, and one plant a rule |
| KS-NULL-EXPECTATION | a null's expected value is derived before it is staked | `E0` for the calibration null (R8c); the sign of `Q` for a blurred calibrated predictor (R8f, by concavity); the shuffle null of `F` is exactly zero where a name's letters cost alike (R5c) and is read by its 95th percentile, which needs no expected value; the binomial 6/32 for KHALF's and KIN's answers under a coin model |
| KS-PRICE-NOT-COST | an observational price and a realised removal cost disagree; report both, never one as the other | the far shares are an observational saving at a seen name, worded so in KFAR's answers; the swap ablation (the first mention replaced, `G`) and A16 (memory past 16 bytes removed) are printed beside them as removals, each named as what it is |
| KS-ONE-WORD-PAIR | a pooled effect can be one pair counted many times | `F` matched within a name; `F` without Lily and name-weighted printed |
| G-SECOND-READ | a test set read twice is not a test | seeds 1 to 5 opened once by the staked run; one reads log across BEATQ-1 and BEATQ-3; BEATQ-3 freezes before BEATQ-1's staked read (section 9); no class split printed before the freeze |
| M-DEVICE-CLASS | the device class is part of the artifact | the kernel module's sha256, gate C3k's replay in the module, f64 in the kernel, f32 files, the exporter's and trainer's commits in every manifest |
| G-REBUILT-AFTER-REMOVAL | one-shot removal under-reports what later layers recompute | no rule reads a removal; A16 masks attention at every set and every position, not one layer once, and the swap changes the text the predictor reads, so no later layer can rebuild what was removed from its input |
| M-LONE-READ-FOR-A-JOINT, M-READER-LEFT-OUT, M-JOINT-NOT-MEASURED | one read for a joint; a fresh reader; a joint unmeasured | section 4: the set, the predictor's own read-out, KFAR's one contrast the only joint read |

## 9. What would stop the run, and what goes back to the research lead

**What stops the run.** A red gate stops the rules of its column in table 6.1; the failure is mended only by an
amendment committed alone before any rerun, saying what had been seen. Fewer than five seed pairs with passing files
stops every rule of that predictor. The staked run does not start until K's, F1500's and T5's seed-9 exports exist in
every rule they are named for and every gate has run on them. A result that is not one of the answers written here goes to the lead before
anything is written.

**What stops the freeze.** The plan does not go to freeze until K's cell is written into section 2: the mode,
`k`, `p_K`, `n`, the rate, the steps, its numbers and multiply-adds a byte, its training seconds on seed 9, the eight
seed-9 cells' scores on the 400 held-out windows of TinyStories-valid drawn against 6,000 steps' draws (stream key "kd
held out"), and the file that holds them with its sha256, each as KD printed it. Mend 5 wrote them in, from
/home/user/runs/kd/heldout_6000.txt (written 23:51:47 UTC, sha256 ae56a6be…5db3a3, section 2), and listed the file in
section 0 as opened at mend 5. Writing the cell in is a change to this text before the freeze, made with the numbers
KD printed; it moves no chance, answer or bar. The ledger made again and committed alone immediately before the freeze
is asked, with no file on it that reads a state, chart or per-position file of seeds 1 to 5 (section 0, "The
ledger"), is the other condition.

**Order with BEATQ-1.** BEATQ-1 prints, from A's files: A's bits in its three classes, `F_A`, its calibration
quantity (`Q_A` here), `ECE`, `N̄` and `E0` for A, and `M_A` on BEATQ-1's own held-out list. `F_A` enters every far
share's denominator here and `Q_A` enters KCAL's and FCAL's differences. So BEATQ-3 is frozen before BEATQ-1's staked
read. If the research lead rules the other order, every number BEATQ-1 has printed by BEATQ-3's freeze is listed in
this text as looked at, with its file, before the freeze. One reads log serves both plans (section 6).

**Each run's cost.** K's exports at 47,892 bytes a second (the kernel's slowest measured rate with the host's softmax,
section 0); F's and A's at arm (a)'s cost, 0.10 s a window (BEATQ-1 section 0); A's `score400`, stride and T files are
BEATQ-1's and cost nothing more here if BEATQ-1 makes them (otherwise BEATQ-1's costs for its 24 exports of A, seed 9
included). A's files on this plan's H3 list and on `swap` are new. The instrument reads in minutes.

| run | bytes or windows a predictor | predictors | each run | all of them |
|---|---|---|---|---|
| K, `score400`, full logp | 51,200 bytes | 5 seeds and 9 | 1.1 s | 7 s |
| K, stride, target-only and the first 64 full | 1,984,384 bytes | 5 seeds and 9 | 41 s | 4.1 min |
| K, T and H, target-only and the first 64 full | 2 × 3,072,000 bytes | 5 seeds and 9 | 2.1 min | 12.8 min |
| K, `swap` | 336,512 bytes | 5 seeds and 9 | 7 s | 42 s |
| F1500, `score400` | 400 windows | 5 seeds and 9 | 40 s | 4 min |
| F1500, stride | 15,503 windows | 5 seeds and 9 | 26 min | 155 min |
| F1500, T and H | 2 × 24,000 windows | 5 seeds and 9 | 80 min, as two runs of 40 min | 480 min |
| F1500, `swap` | 2,629 windows | 5 seeds and 9 | 4.4 min | 26 min |
| F500, `score400` and stride | 15,903 windows | 5 seeds | 26.5 min | 133 min |
| F500, `swap` | 2,629 windows | 5 seeds | 4.4 min | 22 min |
| A, H3 | 24,000 windows | 5 seeds and 9 | 40 min | 240 min |
| A, `swap` | 2,629 windows | 5 seeds and 9 | 4.4 min | 26 min |
| A16, stride (CIRISHolon's side) | 15,503 windows | 5 seeds | 26 min | 130 min |
| both instruments, every rule, nulls, plants | | | under 20 min | under 40 min |

No single export run is over an hour. K's exports are 18 minutes in all. F's are about 13.7 hours of one core, A's new
ones about 4.4 hours, A16's about 2.2 hours. **The trainings are CIRISHolon's, and some go over an hour:** F1500 trains
at arm (a)'s seconds a step for 1,500 steps, and arm (a) took 3,231.9 s on seed 9 and 5,229.7 s on seed 1 on this
machine (scheduler logs x9-a.log and f2-a-s1.log, section 0), so each of F1500's five trainings is about 54 to 87
minutes and goes to the research lead before it is made; F500's five are a third of that each. K's five at the cell
named: the cell trained in 167.6 s on seed 9 (section 2, from KD's training log), so the five are about 14 minutes
of one core in all; a K training over an hour goes to the lead.

**What is kept in the repository**, under `experiments/kindscope/beatq3_data/`: every `manifest.json`, every
`starts.u64`, the H3 lists, both instruments' JSON, the gates' printed numbers and this plan's lines of
`experiments/kindscope/beatq1_reads.jsonl`. The exports stay outside, named by their sha256;
`experiments/kindscope/beatq3_exports.sh` holds every exporter command, one a line, and is the first half of `rerun:`.
The class count of section 0 is committed as `study/forward/beat.quality/beatq3_textcount.py`, the distance count
as `study/forward/beat.quality/beatq3_swapcount.py` and the swap's builder as
`study/forward/beat.quality/beatq3_swapbuild.py`, with the swap `win.u8` and `starts.u64` it writes; the replay of gate C3k is
`experiments/kindscope/beatq3_kreplay.mjs`.

**For the research lead.**
1. The freeze is yours, after three reviews, a mend and an independent read.
2. Whether CIRISHolon's side is asked for the five KD seeds (the process at the cell section 2's rule names, trained
   again on seeds 1 to 5 at that cell's shape, rate and steps, from its own stream "kd windows"; the eight seed-9
   cells' held-out scores are delivered, section 2), and for arm (f)'s ten seeds (1 to 5 at 1,500 and at 500 steps),
   each with its exports in the layout of section 2, is yours to order. F1500's five trainings are each about 54 to
   87 minutes on this machine.
3. F is staked at 1,500 steps and printed at 500. A phone pays the same multiply-adds a byte for both; the 1,500-step
   arm is the better trained of the two at that cost, and F1500 reads three times arm (a)'s bytes (section 2). Staking
   F500 beside it would add four rules (FFAR, FHALF, FIN and FCAL at 500 steps; FMEM has no F500 export), fourteen
   rules with eight paired (`1 − 0.8839^8 = 0.63`). Staking F500 in its place or beside it is yours to rule before
   the freeze.
4. The milestone M1's wording (`study/forward/beat.quality/plan/GANTT.md`, line 12) names "F2's arms (a) and (b), five
   seeds". Whether it names the fast predictors too, so that BEATQ-3's answers count toward M1, is yours.
5. K's cell is named by section 2's rule on held-out windows of TinyStories-valid, also when no cell reads under the
   pair table; a predictor over the pair table has shares under zero, which the rules read as they are. Whether to read K at all in that case is yours.
6. Six rules on twice the standard error leave LEVEL by luck with chance 0.52 for at least one; a stricter bar or more
   seeds is your call, as for BEATQ-1.
7. The milestone ruling and issue 45's row 4 (section 1) bear on BEATQ-2, not on this plan.
8. A16 (arm (a) with attention masked to the last 16 bytes) and the swap ablation are printed references; A16 is an
   export on CIRISHolon's side, 130 minutes for five seeds, yours to order.
9. KMEM and FMEM stake the absolute gap `M`; the relative gap `R` (section 3.6) is printed beside it. Staking `R` in
   its place is yours before the freeze.
10. The premise of row 8's null (section 0) holds for BEATQ-1's calibration rule too: its CAL-A-BETTER is reachable by
    a blurrier arm. BEATQ-1 is not edited from here; the lead may carry this to BEATQ-1's reader.
11. BEATQ-3 freezes before BEATQ-1's staked read (above); the other order is yours to rule.
12. KD's first scored cell (mode 0, `k` = 30, `n` = 1, rate 1e-1, 1,500 steps, seed 9) reads 2.7733 bits a character on
    the 400 scoring windows, against the pair table's 3.3096 and arm (a)'s 1.6379 on seed 9 (section 0). The chances
    were written before it and were not moved; moving them with this number is yours. Two of KD's sweeps chose the
    largest rate tried (1e-1) and one read NaN there. Two KD-lane sweeps at rates over 1e-1 for those two shapes were
    written at 21:58 and 22:00 UTC (/home/user/runs/kd-look/, on the ledger, section 0); the cell rule's rate stays the
    four-rate sweep's, and a wider sweep inside the rule is a change of the rule, yours to order before the freeze.
13. **What a freeze of this plan as staked buys for the goal, and what it does not.** The goal is high speed reasoning
    on a phone. Frozen as it stands, BEATQ-3 reads two fast predictors against arm (a), on three questions: does it keep
    a name read up to 127 bytes back or only the next letter of a word, does it hold its training windows, and does it
    say how sure it is honestly. The two are K, the kernel's process alone, and F, arm (f). Since this plan was staked
    the fast predictors that matter have moved. A table of counts with 5 bytes of context costs no multiply-adds and
    reads 1.5121 bits a character, under arm (a)'s 1.6379. K reads 2.7107 to 2.9508 on its eight scored cells, over the
    table of 2 bytes (2.4482, 50,816 bytes held) at 162 KB of tables. F on seed 9 reads 1.8376 at 500 steps and
    1.5379 at 1,500 steps, the staked F1500, 0.1000 under arm (a)'s 1.6379 on the same windows and 0.0258 over the
    5-byte table's 1.5121 (section 0, mend 4's entry); the chances for F were written before that score and were not
    moved, and moving them is yours. So a freeze buys a clean reading of where K and F lose their bits, gated on a real
    counted table with known answers, and it reads F, which on seed 9 sits near the frontier; it does not read the
    other predictors on or near the frontier: not the counted table itself (T5 checks the instrument
    and enters no rule), not the process on a counted table (KT) and not the map chosen by the byte (KG). At the
    ledger of 00:01:33 UTC KT has no file and KG has two seed-9 totals on the scoring windows, 2.3694 and 2.2098 at
    162,304 and 182,784 bytes held (section 0, mend 5's entry); neither has a cell named by a held-out rule or an
    export. K's named cell reads 2.7107 on the scoring windows. Three courses are yours: freeze it as it stands (K and
    F read, KT and KG left to a later plan, section "What is not claimed"); hold it until KT and KG each have a cell
    named by a held-out rule and exports, and then name the predictors
    again before the freeze (the rules and their words stay; the predictor in the K slot, its cell rule and its
    chances would be restaked, which is your ruling); or re-point it now to the counted table and to KT and KG as
    they come. This paragraph changes no rule, answer, bar or chance.

**What the plan needs from CIRISHolon's side.**
- K: the eight seed-9 cells with their rates (KD's sweep), training seconds and scores, and each of the eight scored on
  400 windows of TinyStories-valid drawn by the sweep's rule with its step count at 6,000 (stream "kd held out"):
  delivered, the held-out scores in /home/user/runs/kd/heldout_6000.txt (section 2); at the cell named, seeds 1 to 5
  trained; for seeds 1 to 5 and 9, exports from a host that runs
  `kernel_rsn.wasm` with `r_reset` at each window: rules `score400` full, stride, `swap`, `list:H3.s<seed>` and K's own
  T (its draws from "kd windows", every fourth draw index at 6,000 steps), target-only with the first 64 full,
  `starts.u64`, every file's sha256, the kernel's, trainer's and tables' sha256 and the cell in the manifest, KD's
  printed score line kept, and the tables files themselves (gate C3k replays them).
- F1500 and F500: exports in the same rules (F500 without T and H); F1500's seed-9 exports in every rule.
- A: arm (a)'s exports on `list:H3.s<seed>` and on `swap` for seeds 1 to 5 and 9; A16's stride exports for seeds 1 to
  5 at the lead's order; the framed process's stride export on seed 9 where it exists.
- T5 (section 2): the 5-byte counted table on arm (a)'s 24,000 seed-9 draws (`Mode::Windows { seed: 9, steps: 1500 }`,
  `cmax` 5, lane/kn 90236eef2), with its packed file and its sha256 in the manifest; target-only log-probabilities
  (f32 natural logs, the first 64 windows full) on the rules `stride:0:129:15503`, `swap`, `train:9:0:24000` and
  `list:H3.s9`, in the exchange layout, under `/home/user/runs/beatq3/T5.s9/<rule>/`. It is read by gates T5-FAR and
  T5-MEM alone; the reading costs counts and lookups, seconds a rule.
- Two exporter rules on request: windows read from a file of `N × 129` bytes (for `swap`, whose windows hold replaced
  bytes) and starts read from a file (for H3, which RATCHET writes).

**What is not claimed.**
- That the process K, or arm (f), reasons or does not. Each answer says where its bits are lost against arm (a).
- That a KFAR-INSIDE predictor does not read the first mention: the shares are an observational saving
  (KS-PRICE-NOT-COST); the swap's `G` is printed beside them.
- **The framed process** (the kernel's process with arm (a)'s chart handed over every 255, 15, 5 and 1 bytes;
  CIRISHolon's M6) is not staked here; its shares on seed 9 are printed where its export exists. It exists on the
  exploring pair only: the chart is arm (a)'s at seed 9, put through a reader fitted on that arm. A later plan would
  need: the framed process on seeds 1 to 5, which needs arm (a)'s stage files of those seeds (opened only after
  RATCHET's plans are frozen) and a reader fitted for each seed on windows apart from the scoring windows; a rule on
  `S(H)` by `H` with its bar written before the read; the reader's own share of the bits separated from the chart's (a
  reader fitted on a random chart of the same size as control); and gates holding the hand-over to the kernel's
  `r_set`.
- **KT and KG.** The kernel's process on a counted table (CIRISHolon's line KT) and the process with its map chosen by
  the byte (line KG) are not read by this plan; what each has printed is on the ledger (section 0; at 00:01:33 UTC,
  KG two seed-9 totals and KT no file). A later plan would read them only
  once each has its cell named by a rule on held-out windows of TinyStories-valid written before its scores are seen
  (as section 2 names K's), with seeds 1 to 5 trained at that cell; and once each has exports in the exchange layout
  of section 2 (`score400` full, stride, `swap`, its own T and `list:H3`), its manifest naming the table it reads, so
  the quantities here apply to it unchanged.
- Anything against any reference but arm (a); F500, A16, the swap and the framed process are printed, not tested.
- Anything at another cell, recipe, step count, text or machine, or on a phone: the cost figures are this machine's.
- That a LEVEL answer shows two predictors alike, or that KCAL-UNDER shows a predictor better calibrated.
- That a name's second mention measures far context in general: it is one kind, at most 127 bytes back, on one text.
- Row 7 on any fast predictor, and any period, chart, key or law.

## 10. The draft's own arithmetic (read by `Audit/prereview_check.py`)

The paired stakes are on `t = m / SE`; their tables give the centre of each hypothesis, and section 3.0 the chance of
crossing a bar. The plants below are rule-step plants run by G-RULE. Paired plants are five-seed sets
`d_s = δ + σ e_s`, `e = (−1, −0.5, 0, 0.5, 1)`: `sd = 0.7906 σ`, `SE = 0.35355 σ`, and `σ = 0.01`, `δ = 0.02` gives
`t = 5.657`. D1's speller: `d_s = 0.9 − 0.05 e_s`, `SE = 0.017678`, `t = 50.9`. D1's carrier: the matched mixture's
far share less 1, `d_s` from −0.9167 to −0.7691, mean −0.8415, `SE = 0.02609`, `t = −32.25`. D2's name prior: `d_s` within
the rounding bound `τ_s` on `F` (at most 0.171 of it), and on the raw share `d_s = 0.2 (1 + 0.25 e_s)`, `SE = 0.017678`,
`t = 11.31`, each `|d_s|` 3.07e5 times `τ_s` or more (the largest, 0.25 over 4.544e-7, 5.5e5). The NONE quantity is the larger
of the two shares' upper bounds; P reads 0, arm (a) 1, D6's first set `0.02 + 2 × 0.01 × 0.7906 / √5 = 0.027` for
each share, under 0.04. The half and inside rules count seeds; D5's sets give 5, 0 and 2.

```prereview
[
{"kind": "stake", "id": "KFAR", "quantity": "t of d_s = S_far(M_lambda_s) - S_far(K_s), the matched mixture's far share less the predictor's, five seeds", "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing", "regions": [{"name": "KFAR-INSIDE", "lo": 2.0}, {"name": "KFAR-FAR", "hi": -2.0}], "separates": [["far share as the matched mixture's", "keeps less at a seen name"], ["far share as the matched mixture's", "keeps more at a seen name"], ["keeps less at a seen name", "keeps more at a seen name"]], "table": [{"hypothesis": "far share as the matched mixture's", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"}, {"hypothesis": "keeps less at a seen name", "label": "true mean 4 SE", "reads": 4.0, "expect": "KFAR-INSIDE"}, {"hypothesis": "keeps more at a seen name", "label": "true mean -4 SE", "reads": -4.0, "expect": "KFAR-FAR"}]},
{"kind": "plant", "id": "P-KFAR-UP", "stake": "KFAR", "lands": 50.9, "must": "KFAR-INSIDE"},
{"kind": "plant", "id": "P-KFAR-DOWN", "stake": "KFAR", "lands": -32.25, "must": "KFAR-FAR"},
{"kind": "plant", "id": "P-KFAR-ZERO", "stake": "KFAR", "lands": 0.0, "must": {"lo": -1.0, "hi": 1.0}},
{"kind": "stake", "id": "KNONEQ", "quantity": "max(mean S_in + 2 SE, mean S_far + 2 SE) over five seeds", "margin": 0.05, "margin_reason": "the table's cells sit at 0, 0.04 and 1; 0.05 is under the 0.06 between 0.04 and the edge 0.1", "regions": [{"name": "KFAR-NONE", "hi": 0.1}], "separates": [["keeps neither", "keeps a share"]], "table": [{"hypothesis": "keeps neither", "label": "the pair table P in the X slot", "reads": 0.0, "expect": "KFAR-NONE"}, {"hypothesis": "keeps neither", "label": "gate D6's first set", "reads": 0.04, "expect": "KFAR-NONE"}, {"hypothesis": "keeps a share", "label": "arm (a) in the X slot", "reads": 1.0, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-KNONE-P", "stake": "KNONEQ", "lands": 0.0, "must": "KFAR-NONE"},
{"kind": "plant", "id": "P-KNONE-A", "stake": "KNONEQ", "lands": 1.0, "must": {"lo": 0.2}},
{"kind": "stake", "id": "FFAR", "quantity": "t of d_s = S_far(M_lambda_s) - S_far(F_s), the matched mixture's far share less the predictor's, F1500, five seeds", "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing", "regions": [{"name": "FFAR-INSIDE", "lo": 2.0}, {"name": "FFAR-FAR", "hi": -2.0}], "separates": [["far share as the matched mixture's", "keeps less at a seen name"], ["far share as the matched mixture's", "keeps more at a seen name"], ["keeps less at a seen name", "keeps more at a seen name"]], "table": [{"hypothesis": "far share as the matched mixture's", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"}, {"hypothesis": "keeps less at a seen name", "label": "true mean 4 SE", "reads": 4.0, "expect": "FFAR-INSIDE"}, {"hypothesis": "keeps more at a seen name", "label": "true mean -4 SE", "reads": -4.0, "expect": "FFAR-FAR"}]},
{"kind": "plant", "id": "P-FFAR-UP", "stake": "FFAR", "lands": 50.9, "must": "FFAR-INSIDE"},
{"kind": "plant", "id": "P-FFAR-DOWN", "stake": "FFAR", "lands": -32.25, "must": "FFAR-FAR"},
{"kind": "plant", "id": "P-FFAR-ZERO", "stake": "FFAR", "lands": 0.0, "must": {"lo": -1.0, "hi": 1.0}},
{"kind": "stake", "id": "FNONEQ", "quantity": "max(mean S_in + 2 SE, mean S_far + 2 SE) over five seeds, F1500", "margin": 0.05, "margin_reason": "the table's cells sit at 0, 0.04 and 1; 0.05 is under the 0.06 between 0.04 and the edge 0.1", "regions": [{"name": "FFAR-NONE", "hi": 0.1}], "separates": [["keeps neither", "keeps a share"]], "table": [{"hypothesis": "keeps neither", "label": "the pair table P in the X slot", "reads": 0.0, "expect": "FFAR-NONE"}, {"hypothesis": "keeps neither", "label": "gate D6's first set", "reads": 0.04, "expect": "FFAR-NONE"}, {"hypothesis": "keeps a share", "label": "arm (a) in the X slot", "reads": 1.0, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-FNONE-P", "stake": "FNONEQ", "lands": 0.0, "must": "FFAR-NONE"},
{"kind": "plant", "id": "P-FNONE-A", "stake": "FNONEQ", "lands": 1.0, "must": {"lo": 0.2}},
{"kind": "stake", "id": "D2-RAW", "quantity": "the largest over the five seeds of |d_s| / tau_s on gate D2's made name prior, tau_s the rounding bound of section 3.3", "margin": 0.5, "margin_reason": "the staked form reads 0.171 and the bar sits at 1, so 0.83 lies between them; the raw form reads over 3e5", "regions": [{"name": "CONVICTED", "lo": 1.0}], "separates": [["share on F", "share on raw bits"]], "table": [{"hypothesis": "share on F", "label": "the staked form, X stored as f32", "reads": 0.171, "expect": "BETWEEN"}, {"hypothesis": "share on raw bits", "label": "the planted fault, |d_s| 0.15 to 0.25 over tau_s 4.54e-7 to 4.88e-7", "reads": 550000.0, "expect": "CONVICTED"}]},
{"kind": "plant", "id": "P-D2-RAW", "stake": "D2-RAW", "lands": 550000.0, "must": "CONVICTED"},
{"kind": "stake", "id": "KHALF", "quantity": "count of the five seeds with S_far(K_s) at or over one half", "margin": 0.4, "margin_reason": "the count is a whole number; an edge half way between two counts is 0.5 from both, and 0.4 is under that", "regions": [{"name": "KHALF-LESS", "hi": 1.5}, {"name": "KHALF-MOST", "lo": 3.5}], "separates": [["keeps less than most", "keeps most"]], "table": [{"hypothesis": "keeps less than most", "label": "every seed under one half", "reads": 0, "expect": "KHALF-LESS"}, {"hypothesis": "keeps most", "label": "every seed over one half", "reads": 5, "expect": "KHALF-MOST"}, {"hypothesis": "straddles", "label": "two seeds over", "reads": 2, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-KHALF-MOST", "stake": "KHALF", "lands": 5, "must": "KHALF-MOST"},
{"kind": "plant", "id": "P-KHALF-LESS", "stake": "KHALF", "lands": 0, "must": "KHALF-LESS"},
{"kind": "plant", "id": "P-KHALF-SPLIT", "stake": "KHALF", "lands": 2, "must": {"lo": 1.5, "hi": 3.5}},
{"kind": "stake", "id": "FHALF", "quantity": "count of the five seeds with S_far(F_s) at or over one half, F1500", "margin": 0.4, "margin_reason": "the count is a whole number; an edge half way between two counts is 0.5 from both, and 0.4 is under that", "regions": [{"name": "FHALF-LESS", "hi": 1.5}, {"name": "FHALF-MOST", "lo": 3.5}], "separates": [["keeps less than most", "keeps most"]], "table": [{"hypothesis": "keeps less than most", "label": "every seed under one half", "reads": 0, "expect": "FHALF-LESS"}, {"hypothesis": "keeps most", "label": "every seed over one half", "reads": 5, "expect": "FHALF-MOST"}, {"hypothesis": "straddles", "label": "three seeds over", "reads": 3, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-FHALF-MOST", "stake": "FHALF", "lands": 5, "must": "FHALF-MOST"},
{"kind": "plant", "id": "P-FHALF-LESS", "stake": "FHALF", "lands": 0, "must": "FHALF-LESS"},
{"kind": "plant", "id": "P-FHALF-SPLIT", "stake": "FHALF", "lands": 2, "must": {"lo": 1.5, "hi": 3.5}},
{"kind": "stake", "id": "KIN", "quantity": "count of the five seeds with S_in(K_s) at or over one half", "margin": 0.4, "margin_reason": "the count is a whole number; an edge half way between two counts is 0.5 from both, and 0.4 is under that", "regions": [{"name": "KIN-LESS", "hi": 1.5}, {"name": "KIN-MOST", "lo": 3.5}], "separates": [["keeps less than most", "keeps most"]], "table": [{"hypothesis": "keeps less than most", "label": "every seed under one half", "reads": 0, "expect": "KIN-LESS"}, {"hypothesis": "keeps most", "label": "every seed over one half", "reads": 5, "expect": "KIN-MOST"}, {"hypothesis": "straddles", "label": "two seeds over", "reads": 2, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-KIN-MOST", "stake": "KIN", "lands": 5, "must": "KIN-MOST"},
{"kind": "plant", "id": "P-KIN-LESS", "stake": "KIN", "lands": 0, "must": "KIN-LESS"},
{"kind": "plant", "id": "P-KIN-SPLIT", "stake": "KIN", "lands": 2, "must": {"lo": 1.5, "hi": 3.5}},
{"kind": "stake", "id": "FIN", "quantity": "count of the five seeds with S_in(F_s) at or over one half, F1500", "margin": 0.4, "margin_reason": "the count is a whole number; an edge half way between two counts is 0.5 from both, and 0.4 is under that", "regions": [{"name": "FIN-LESS", "hi": 1.5}, {"name": "FIN-MOST", "lo": 3.5}], "separates": [["keeps less than most", "keeps most"]], "table": [{"hypothesis": "keeps less than most", "label": "every seed under one half", "reads": 0, "expect": "FIN-LESS"}, {"hypothesis": "keeps most", "label": "every seed over one half", "reads": 5, "expect": "FIN-MOST"}, {"hypothesis": "straddles", "label": "three seeds over", "reads": 3, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-FIN-MOST", "stake": "FIN", "lands": 5, "must": "FIN-MOST"},
{"kind": "plant", "id": "P-FIN-LESS", "stake": "FIN", "lands": 0, "must": "FIN-LESS"},
{"kind": "plant", "id": "P-FIN-SPLIT", "stake": "FIN", "lands": 2, "must": {"lo": 1.5, "hi": 3.5}},
{"kind": "stake", "id": "KCAL", "quantity": "t of d_s = Q_K(s) - Q_A(s), Q = ECE less its null's mean, five seeds", "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing", "regions": [{"name": "KCAL-OVER", "lo": 2.0}, {"name": "KCAL-UNDER", "hi": -2.0}], "separates": [["no difference", "K further over its floor"], ["no difference", "K further under its floor"], ["K further over its floor", "K further under its floor"]], "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"}, {"hypothesis": "K further over its floor", "label": "true mean 4 SE", "reads": 4.0, "expect": "KCAL-OVER"}, {"hypothesis": "K further under its floor", "label": "true mean -4 SE", "reads": -4.0, "expect": "KCAL-UNDER"}]},
{"kind": "plant", "id": "P-KCAL-UP", "stake": "KCAL", "lands": 5.657, "must": "KCAL-OVER"},
{"kind": "plant", "id": "P-KCAL-DOWN", "stake": "KCAL", "lands": -5.657, "must": "KCAL-UNDER"},
{"kind": "stake", "id": "FCAL", "quantity": "t of d_s = Q_F(s) - Q_A(s), Q = ECE less its null's mean, F1500, five seeds", "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing", "regions": [{"name": "FCAL-OVER", "lo": 2.0}, {"name": "FCAL-UNDER", "hi": -2.0}], "separates": [["no difference", "F further over its floor"], ["no difference", "F further under its floor"], ["F further over its floor", "F further under its floor"]], "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"}, {"hypothesis": "F further over its floor", "label": "true mean 4 SE", "reads": 4.0, "expect": "FCAL-OVER"}, {"hypothesis": "F further under its floor", "label": "true mean -4 SE", "reads": -4.0, "expect": "FCAL-UNDER"}]},
{"kind": "plant", "id": "P-FCAL-UP", "stake": "FCAL", "lands": 5.657, "must": "FCAL-OVER"},
{"kind": "plant", "id": "P-FCAL-DOWN", "stake": "FCAL", "lands": -5.657, "must": "FCAL-UNDER"},
{"kind": "stake", "id": "KMEM", "quantity": "t of d_s = M_K(s) - M_A(s), five seeds", "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing", "regions": [{"name": "KMEM-MORE", "lo": 2.0}, {"name": "KMEM-LESS", "hi": -2.0}], "separates": [["no difference", "K holds more"], ["no difference", "K holds less"], ["K holds more", "K holds less"]], "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"}, {"hypothesis": "K holds more", "label": "true mean 4 SE", "reads": 4.0, "expect": "KMEM-MORE"}, {"hypothesis": "K holds less", "label": "true mean -4 SE", "reads": -4.0, "expect": "KMEM-LESS"}]},
{"kind": "plant", "id": "P-KMEM-UP", "stake": "KMEM", "lands": 5.657, "must": "KMEM-MORE"},
{"kind": "plant", "id": "P-KMEM-DOWN", "stake": "KMEM", "lands": -5.657, "must": "KMEM-LESS"},
{"kind": "stake", "id": "FMEM", "quantity": "t of d_s = M_F(s) - M_A(s), F1500, five seeds", "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing", "regions": [{"name": "FMEM-MORE", "lo": 2.0}, {"name": "FMEM-LESS", "hi": -2.0}], "separates": [["no difference", "F holds more"], ["no difference", "F holds less"], ["F holds more", "F holds less"]], "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"}, {"hypothesis": "F holds more", "label": "true mean 4 SE", "reads": 4.0, "expect": "FMEM-MORE"}, {"hypothesis": "F holds less", "label": "true mean -4 SE", "reads": -4.0, "expect": "FMEM-LESS"}]},
{"kind": "plant", "id": "P-FMEM-UP", "stake": "FMEM", "lands": 5.657, "must": "FMEM-MORE"},
{"kind": "plant", "id": "P-FMEM-DOWN", "stake": "FMEM", "lands": -5.657, "must": "FMEM-LESS"},
{"kind": "stake", "id": "D4-FLOOR", "quantity": "a seed's denominator in units of its own jackknife standard error (gate D4)", "margin": 0.5, "margin_reason": "the made denominators sit at 3 and 5 standard errors, one unit from the floor at 4; half a unit is under that", "regions": [{"name": "READ", "lo": 4.0}], "separates": [["over the floor", "under the floor"]], "table": [{"hypothesis": "over the floor", "label": "made at 5 se", "reads": 5.0, "expect": "READ"}, {"hypothesis": "under the floor", "label": "made at 3 se", "reads": 3.0, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-D4-LOW", "stake": "D4-FLOOR", "lands": 3.0, "must": {"hi": 3.5}},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "KNONEQ": ["KFAR-NONE", "BETWEEN"], "KFAR": ["KFAR-INSIDE", "BETWEEN", "KFAR-FAR"]}, "branches": [{"id": "KFAR-VOID", "when": {"gate": ["fail"]}}, {"id": "KFAR-NONE", "when": {"gate": ["pass"], "KNONEQ": ["KFAR-NONE"]}}, {"id": "KFAR-INSIDE", "when": {"gate": ["pass"], "KNONEQ": ["BETWEEN"], "KFAR": ["KFAR-INSIDE"]}}, {"id": "KFAR-LEVEL", "when": {"gate": ["pass"], "KNONEQ": ["BETWEEN"], "KFAR": ["BETWEEN"]}}, {"id": "KFAR-FAR", "when": {"gate": ["pass"], "KNONEQ": ["BETWEEN"], "KFAR": ["KFAR-FAR"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "FNONEQ": ["FFAR-NONE", "BETWEEN"], "FFAR": ["FFAR-INSIDE", "BETWEEN", "FFAR-FAR"]}, "branches": [{"id": "FFAR-VOID", "when": {"gate": ["fail"]}}, {"id": "FFAR-NONE", "when": {"gate": ["pass"], "FNONEQ": ["FFAR-NONE"]}}, {"id": "FFAR-INSIDE", "when": {"gate": ["pass"], "FNONEQ": ["BETWEEN"], "FFAR": ["FFAR-INSIDE"]}}, {"id": "FFAR-LEVEL", "when": {"gate": ["pass"], "FNONEQ": ["BETWEEN"], "FFAR": ["BETWEEN"]}}, {"id": "FFAR-FAR", "when": {"gate": ["pass"], "FNONEQ": ["BETWEEN"], "FFAR": ["FFAR-FAR"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "KHALF": ["KHALF-LESS", "BETWEEN", "KHALF-MOST"]}, "branches": [{"id": "KHALF-VOID", "when": {"gate": ["fail"]}}, {"id": "KHALF-LESS", "when": {"gate": ["pass"], "KHALF": ["KHALF-LESS"]}}, {"id": "KHALF-SPLIT", "when": {"gate": ["pass"], "KHALF": ["BETWEEN"]}}, {"id": "KHALF-MOST", "when": {"gate": ["pass"], "KHALF": ["KHALF-MOST"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "FHALF": ["FHALF-LESS", "BETWEEN", "FHALF-MOST"]}, "branches": [{"id": "FHALF-VOID", "when": {"gate": ["fail"]}}, {"id": "FHALF-LESS", "when": {"gate": ["pass"], "FHALF": ["FHALF-LESS"]}}, {"id": "FHALF-SPLIT", "when": {"gate": ["pass"], "FHALF": ["BETWEEN"]}}, {"id": "FHALF-MOST", "when": {"gate": ["pass"], "FHALF": ["FHALF-MOST"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "KIN": ["KIN-LESS", "BETWEEN", "KIN-MOST"]}, "branches": [{"id": "KIN-VOID", "when": {"gate": ["fail"]}}, {"id": "KIN-LESS", "when": {"gate": ["pass"], "KIN": ["KIN-LESS"]}}, {"id": "KIN-SPLIT", "when": {"gate": ["pass"], "KIN": ["BETWEEN"]}}, {"id": "KIN-MOST", "when": {"gate": ["pass"], "KIN": ["KIN-MOST"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "FIN": ["FIN-LESS", "BETWEEN", "FIN-MOST"]}, "branches": [{"id": "FIN-VOID", "when": {"gate": ["fail"]}}, {"id": "FIN-LESS", "when": {"gate": ["pass"], "FIN": ["FIN-LESS"]}}, {"id": "FIN-SPLIT", "when": {"gate": ["pass"], "FIN": ["BETWEEN"]}}, {"id": "FIN-MOST", "when": {"gate": ["pass"], "FIN": ["FIN-MOST"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "KCAL": ["KCAL-OVER", "BETWEEN", "KCAL-UNDER"]}, "branches": [{"id": "KCAL-VOID", "when": {"gate": ["fail"]}}, {"id": "KCAL-OVER", "when": {"gate": ["pass"], "KCAL": ["KCAL-OVER"]}}, {"id": "KCAL-LEVEL", "when": {"gate": ["pass"], "KCAL": ["BETWEEN"]}}, {"id": "KCAL-UNDER", "when": {"gate": ["pass"], "KCAL": ["KCAL-UNDER"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "FCAL": ["FCAL-OVER", "BETWEEN", "FCAL-UNDER"]}, "branches": [{"id": "FCAL-VOID", "when": {"gate": ["fail"]}}, {"id": "FCAL-OVER", "when": {"gate": ["pass"], "FCAL": ["FCAL-OVER"]}}, {"id": "FCAL-LEVEL", "when": {"gate": ["pass"], "FCAL": ["BETWEEN"]}}, {"id": "FCAL-UNDER", "when": {"gate": ["pass"], "FCAL": ["FCAL-UNDER"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "KMEM": ["KMEM-MORE", "BETWEEN", "KMEM-LESS"]}, "branches": [{"id": "KMEM-VOID", "when": {"gate": ["fail"]}}, {"id": "KMEM-MORE", "when": {"gate": ["pass"], "KMEM": ["KMEM-MORE"]}}, {"id": "KMEM-LEVEL", "when": {"gate": ["pass"], "KMEM": ["BETWEEN"]}}, {"id": "KMEM-LESS", "when": {"gate": ["pass"], "KMEM": ["KMEM-LESS"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "FMEM": ["FMEM-MORE", "BETWEEN", "FMEM-LESS"]}, "branches": [{"id": "FMEM-VOID", "when": {"gate": ["fail"]}}, {"id": "FMEM-MORE", "when": {"gate": ["pass"], "FMEM": ["FMEM-MORE"]}}, {"id": "FMEM-LEVEL", "when": {"gate": ["pass"], "FMEM": ["BETWEEN"]}}, {"id": "FMEM-LESS", "when": {"gate": ["pass"], "FMEM": ["FMEM-LESS"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "D4-FLOOR": ["READ", "BETWEEN"]}, "branches": [{"id": "D4-RED-GATE", "when": {"gate": ["fail"]}}, {"id": "D4-READ", "when": {"gate": ["pass"], "D4-FLOOR": ["READ"]}}, {"id": "D4-VOID", "when": {"gate": ["pass"], "D4-FLOOR": ["BETWEEN"]}}]},
{"kind": "branches", "outcomes": {"gate": ["pass", "fail"], "D2-RAW": ["CONVICTED", "BETWEEN"]}, "branches": [{"id": "D2-RED-GATE", "when": {"gate": ["fail"]}}, {"id": "D2-CONVICTED", "when": {"gate": ["pass"], "D2-RAW": ["CONVICTED"]}}, {"id": "D2-MISSED", "when": {"gate": ["pass"], "D2-RAW": ["BETWEEN"]}}]},
{"kind": "numbers", "cited": [{"value": "1.6291", "source": "study/forward/beat.quality/issues/RATCHET_45.md"}, {"value": "1.6760", "source": "study/forward/beat.quality/issues/RATCHET_45.md"}, {"value": "11,942", "source": "experiments/kindscope/PREREG_BEATQ1.md"}, {"value": "3,296", "source": "experiments/kindscope/PREREG_BEATQ1.md"}, {"value": "12,468", "source": "experiments/kindscope/PREREG_BEATQ1.md"}, {"value": "1,123,946", "source": "experiments/kindscope/PREREG_BEATQ1.md"}, {"value": "0.0376", "source": "experiments/kindscope/PREREG_BEATQ1.md"}, {"value": "0.26 to 2.19", "source": "experiments/kindscope/PREREG_BEATQ1.md"}, {"value": "0.10 s a window", "source": "experiments/kindscope/PREREG_BEATQ1.md"}, {"value": "1,077,623", "source": "derived: this plan's class count of the scoring text (section 0's script)"}, {"value": "355,348", "source": "derived: this plan's class count of the scoring text (section 0's script)"}, {"value": "61,614", "source": "derived: this plan's class count of the scoring text (section 0's script)"}, {"value": "489,799", "source": "derived: this plan's class count of the scoring text (section 0's script)"}, {"value": "3.311155", "source": "derived: the byte-pair table counted on TinyStories-valid, mean bits over the predicted bytes of stride:0:129:15503"}, {"value": "3.311175", "source": "derived: the same table on the scoring text as one stream (BEATQ-1's 3.311)"}, {"value": "4.446643", "source": "derived: the byte table counted on TinyStories-valid, mean bits over the predicted bytes of stride:0:129:15503"}, {"value": "47,892", "source": "literature: CIRISHolon engine/kernel/briefs/REASON.md part 6.3, branch claude/reason-tier-537 (read only)"}, {"value": "63,556", "source": "literature: CIRISHolon REASON.md part 6.3"}, {"value": "156,722", "source": "literature: CIRISHolon REASON.md part 6.3"}, {"value": "3,588,096", "source": "literature: CIRISHolon REASON.md part 6.3"}, {"value": "1,228,800", "source": "literature: CIRISHolon REASON.md part 6.3"}, {"value": "20,296", "source": "literature: CIRISHolon REASON.md part 6.3"}, {"value": "0.1161", "source": "derived: Student's law, 4 degrees, P(|t| > 2)"}, {"value": "0.52", "source": "derived: 1 - (1 - 0.1161)^6"}, {"value": "0.70", "source": "derived: 6 x 0.1161"}, {"value": "0.63", "source": "derived: 1 - (1 - 0.1161)^8"}, {"value": "0.1875", "source": "derived: 6/32, the binomial chance of 4 or 5 of 5 at one half"}, {"value": "0.625", "source": "derived: 20/32, the binomial chance of 2 or 3 of 5 at one half"}, {"value": "3.2e-5", "source": "derived: the normal law's upper tail beyond 4 standard deviations"}, {"value": "4.8e-6", "source": "derived: 2 x 40 x 2^-24"}, {"value": "50.9", "source": "derived: m = 0.9, SE = 0.05 x 0.35355, t = 0.9 / 0.017678"}, {"value": "14.14", "source": "derived: 0.1 / (0.02 x 0.35355)"}, {"value": "41 s", "source": "derived: 1,984,384 bytes / 47,892 bytes a second = 41.4 s"}, {"value": "2.1 min", "source": "derived: 6,144,000 bytes / 47,892 bytes a second = 128 s"}, {"value": "12.8 min", "source": "derived: 6 x 128 s"}, {"value": "4.1 min", "source": "derived: 6 x 41.4 s"}, {"value": "155 min", "source": "derived: 6 x 15,503 x 0.10 s"}, {"value": "133 min", "source": "derived: 5 x 15,903 x 0.10 s"}, {"value": "32.25", "source": "derived: D1's carrier, d_s = S_far(M) - 1 with the matched lambda by bisection on D1's made costs; mean -0.8415, SE 0.02609"}, {"value": "0.6245", "source": "derived: D1's made costs, S_in of the mixture at lambda 0.5, (3 + log2(0.5 x 2^-1.5 + 0.5 x 2^-3)) / 1.5"}, {"value": "0.7316", "source": "derived: D1's made costs, S_far of the mixture at lambda 0.5"}, {"value": "11.31", "source": "derived: d_s = 0.2 (1 + 0.25 e_s), t = 0.2 / (0.05 x 0.35355)"}, {"value": "844", "source": "derived: mend 1's distance count of the scoring text (section 0's second script)"}, {"value": "1,546", "source": "derived: mend 1's distance count of the scoring text (section 0's second script)"}, {"value": "906", "source": "derived: mend 1's distance count of the scoring text (section 0's second script)"}, {"value": "2,629", "source": "derived: mend 1's count of stride windows holding a second mention (section 0's second script)"}, {"value": "58,000", "source": "derived: 150,750 x exp(-24,000 x (3.98 + 1.99) / 150,750)"}, {"value": "22,400", "source": "derived: 150,750 x exp(-(24,000 x 3.98 + 96,000 x 1.99) / 150,750)"}, {"value": "1,130,880", "source": "literature: CIRISHolon engine/kernel/briefs/REASON.md, the table of costs (read only)"}, {"value": "480 min", "source": "derived: 6 x 48,000 x 0.10 s"}, {"value": "240 min", "source": "derived: 6 x 24,000 x 0.10 s"}, {"value": "13.7 hours", "source": "derived: 4 + 155 + 480 + 26 + 133 + 22 minutes = 820 minutes"}, {"value": "54 to 87", "source": "derived: 3,231.9 s and 5,229.7 s, arm (a)'s training seconds on seeds 9 and 1 on this machine"}]},
{"kind": "new_files", "paths": ["experiments/kindscope/beatq3.py", "experiments/kindscope/beatq3_b.py", "experiments/kindscope/beatq3_sheet.md", "experiments/kindscope/beatq3_result.json", "experiments/kindscope/BEATQ3_RESULTS.md", "experiments/kindscope/beatq3_exports.sh", "study/forward/beat.quality/beatq3_textcount.py", "study/forward/beat.quality/beatq3_swapcount.py", "study/forward/beat.quality/beatq3_swapbuild.py", "experiments/kindscope/beatq3_kreplay.mjs", "experiments/kindscope/beatq1_reads.jsonl"]}
]
```

## What changed from the design this plan started from, and why

| change | why |
|---|---|
| `S_far` reads BEATQ-1's within-name saving `F`, not the raw bits of second-mention letters | a name's letters after its first are letters after letters, so spelling alone lowers their raw bits; `F` subtracts the name's own first-mention cost at the same bin. Gate D2 convicts the raw form (`t = −14.14` on a made level predictor) (draft 1's D2; mend 1 rebuilt D2 as a made name prior on the matched contrast, where the raw form reads `t = 11.31`) |
| a fourth class MN takes mention letters out of IN and ST | so that the spelling share and the far share read no byte in common |
| KHALF and FHALF have three answers (MOST at 4 or 5 seeds, LESS at 0 or 1, SPLIT at 2 or 3) | with two answers a straddle of the edge reads as "under" beside a predictor far under it |
| the denominator floor is `D ≥ 4 se`, `se` the jackknife over 20 groups of each seed's own windows | the exploring pair is one seed and gives no spread across seeds, and its class bits are not computed before the freeze; the jackknife reads A and P only, never the predictor graded |
| F is staked at 1,500 steps, F500 printed | the phone pays the same for both; ten rules raise the family figure to 0.63; the ruling is the lead's (section 9, item 3) |
| BEATQ-1's calibration `K` renamed `Q` | the letter K names the process |
| F draws arm (a)'s training windows and K its own ("kd windows", mend 1); one held-out list H a seed excludes both; K is reset at each window (gate C7) | so that H is held out for every predictor of a seed, and so that every predictor reads a fresh context a window (draft 1 required K to draw arm (a)'s windows; KD's trainer draws its own, so mend 1 reads K's own draws as T) |
| a byte table bound in C5 (4.4466) in place of BEATQ-1's 3.0 | a fast predictor can read over 3.0 and still have learned; the byte table is the floor under which a predictor has used the byte before |

## Mend 1: every hole and its fix

Draft 1 is kept unchanged at `experiments/kindscope/drafts/PREREG_BEATQ3.draft1.md` (commit 58c6920c's text), with the
three reviews in `study/forward/beat.quality/reviews/` (`BEATQ3_REVIEW_HOLES.md`, `BEATQ3_REVIEW_RELATIONAL.md`,
`BEATQ3_REVIEW_BARS.md`). HOLES, RELATIONAL and BARS name the reviewer. Every hole is fixed; none is answered by
keeping the text, except the rotated null (RELATIONAL 7), which is printed and not gated, for the reason given.
Where two reviewers proposed different fixes, the row says which was followed and why.

| hole | reviewer | fix | where |
|---|---|---|---|
| H is built 129 bytes from arm (a)'s starts, but F1500 trains on 385 bytes of each draw: about a quarter of H is F's training text, pushing FMEM toward LESS | HOLES 1, RELATIONAL 5, BARS 1 | one list H3 a seed for every predictor: a candidate is kept when no byte lies in `[d, d + 384]` of any arm (a) draw `d` and none in any of K's draws; about 58,000 kept with K at 1,500 steps and 22,400 at 6,000 (derived), VOID under 12,000; A exported again on it (240 min); R6a checks the 385-byte span, its plant BEATQ-1's list offered as F's H. Followed BARS's one list for A, K and F (HOLES and RELATIONAL asked for one list for each pair; one list for all three serves both and keeps A's slot the same in KMEM and FMEM) | sections 2 (window rules), 3.6, 6 (R6a), 9 |
| KD draws from stream key "kd windows", not "windows", so R6a fails on every seed as the code stands | BARS 2 | BARS's second option: T for K is its own draws (key "kd windows", every fourth draw index at 6,000 steps) and H3 excludes arm (a)'s and K's draws together; R6a replays both streams. Followed because it needs no change on CIRISHolon's side and R6a can check it; the first option needs a code change the lead would have to order. KMEM's chances stay at draft 1's: its VOID chance of 0.10 now covers the H3 count floor | sections 2, 3.6, 6 (R6a) |
| K's recipe misstated (AdamW 3e-3 at 1,500 steps); KD chooses its rate among four and trains at 1,500 and 6,000; the mend was to name only `k`, mode, `n`; mode 1 lacks `p_K`; C1 checks no rate or steps; the rule naming the shape across eight cells is undefined | HOLES 2, BARS 3 | K's recipe written from kd.rs and kproc.rs (16 windows of 129 bytes, reset from the learned `c0` in training, AdamW 0.9/0.95, decay 0.1 off `c0`, `b`, `w0`, warm-up 100, cosine); K's cell is (mode, `k`, `p_K`, `n`, rate, steps), the rate KD's sweep's; the cell is named by the least bits on 400 held-out windows of TinyStories-valid built against 6,000 steps' draws, ties to fewer multiply-adds then fewer steps; seeds 1 to 5 trained at that cell; C1 checks every field and the reset statement against the manifest, with a plant at another rate; the labels name the cell | sections 0, 2, 5, 6 (C1), 9 |
| KFAR read only the sign of `S_in − S_far`; with both shares low SPELLER is returned for a predictor that keeps neither; LEVEL is reached by a predictor no better than the pair table | HOLES 3, RELATIONAL 1 | KFAR-NONE added (both shares' upper bounds `m + 2 SE` at or under 0.1, a bar set now; P in the X slot reads NONE, gate C4; gate D6), checked before the contrast; and HOLES's second option: the answers renamed INSIDE / LEVEL / FAR, with count rules KIN and FIN on `S_in ≥ 1/2` beside KHALF and FHALF. Both reviewers' fixes were taken: NONE answers RELATIONAL's case and KIN answers HOLES's spelling-level case. Chances: KFAR-NONE 0.05 and FFAR-NONE 0.02, taken from LEVEL, which held the both-low case in draft 1; KIN and FIN new | stake block; sections 3.3, 3.4b, 6 (C4, D5, D6), 10 |
| "Alike" is defined by no operation: arm (a) mixed with P at every row gives unequal shares (0.6245 and 0.7316 on D1's made costs), so a predictor weakened alike everywhere reads CARRIER | RELATIONAL 2 | the contrast is redefined as that operation: `d_s = S_far(M_λs) − S_far(X_s)`, `M_λ` arm (a) mixed with P in probability at every row and `λ_s` matched to X's share inside words (smallest `λ`, 1 at A, 0 at P); gate R5e offers the mixture itself and must read LEVEL within 1e-8. RELATIONAL asked for R5e to be printed before the freeze and the contrast redefined if it was not LEVEL; A's seed-9 stride export does not exist at the mend, and the made-cost arithmetic already shows it would not be LEVEL, so the contrast is redefined now | sections 3.3, 4, 6 (R5e, D1, D2), 10 |
| "A calibrated predictor has `E[Q] = 0` whatever its sharpness" holds only when outcomes follow the predictor's own rows; a calibrated, less refined predictor has `E[Q] < 0`, so KCAL-BETTER is reachable by a blurrier K | RELATIONAL 3 | the premise stated and the sign derived by concavity (section 0); gate R8f, a blurred calibrated predictor, must read `Q < 0` on 15 of 20 made sets, its plant a null drawn from the outcome rows; the answers renamed OVER and UNDER, and UNDER worded as not "better calibrated"; item 10 carries the same premise to BEATQ-1 for the lead | sections 0, 3.5, 5, 6 (R8f), 9 |
| SPELLER claimed the predictor "drops the far context" from an observational saving (KS-PRICE-NOT-COST, not in section 8) | RELATIONAL 4 | INSIDE worded as "saves a smaller share at a seen name than the matched mixture", with "does not read the first mention" named as not claimed; the swap ablation (the first mention replaced by another name of its length, `G` printed for A, K, F1500, F500); KS-PRICE-NOT-COST added to section 8 | sections 2, 3.3, 8, 9 |
| M-PLANT-OBS: K's expected answers are absences, and every carried plant uses A's file as its base | RELATIONAL 6 | R5d, R6c and R8d run again with K's and F1500's seed-9 files as the base, the planted difference read by the rule step; the staked run does not start without those exports | sections 6, 8, 9 |
| Gates run on seed-9 K and F1500 only "where they exist" | HOLES 10 | seed-9 K and F1500 exports in every rule required before the staked run and listed in what is needed from CIRISHolon | sections 6, 9 |
| VOID lists disagree with the gate table: "C1 to C7" names a gate C6 that does not exist; C3b implicit; R5d in neither far rule's list; D3 missing from CAL and MEM; C5 lets a printed-only F500 void staked rules | HOLES 11, BARS 4 | table 6.1 lists each rule's gates by id, and every `-VOID` condition reads "a gate of its column"; C6 dropped; R5d, R5e, D1, D2, D6 under the far rules; D3 under FAR, CAL, MEM; C5 split into C5a (staked) and C5b (F500's printout only) | sections 3.3 to 3.6, 6.1 |
| D1's second made set contradicts itself ("P's costs on IN" gives `S_in = 0`); ST, OT and neither-letter costs unsaid | BARS 5 | the carrier's IN cost is `3 − 1.5 x_s` (P's less `x_s` of P's less A's), A's on every other byte; neither-mention letters cost 3.5 under P and 3 under A; the carrier's numbers on the matched contrast given (`t = −32.25`) | section 6 (D1), 10 |
| No gate checks that K's log-probabilities come from `kernel_rsn.wasm` | HOLES 9 | gate C3k: RATCHET's replay in Node runs the module by its sha256 on K's tables on the first 64 `score400` windows, within 4.8e-6 nats; plant a tables entry changed after the export | sections 6 (C3k), 9 |
| K's fallback shape chosen by bits on the scoring windows | HOLES 12 | every choice of K's cell is by held-out windows of TinyStories-valid; the scoring windows are not read in it | sections 2, 9 (item 5) |
| The question line says "20 to 127 bytes back"; F takes second mentions at any distance | HOLES 4 | "up to 127"; 844, 1,546 and 906 second mentions counted at 1 to 19, 20 to 63 and 64 to 127 bytes; `F` and `S_far` printed in those bins; R5b checks the counts | sections 0, 1, 3.3, 6 (R5b) |
| No ablation separates memory from numbers from training | HOLES 5 | A16, arm (a) with attention masked to the last 16 bytes, printed with its shares and `F` by distance; 130 min on CIRISHolon's side, the lead's to order | sections 2, 9 (item 8) |
| FFAR and FHALF confound F's frame read with three times arm (a)'s training bytes | HOLES 6 | the confound stated beside F's definition; `S_far(F500) − S_far(F1500)` and `S_in(F500) − S_in(F1500)` printed per seed | section 2 |
| KMEM's absolute gap reads capacity and level of gain over counting | HOLES 7 | the relative gap `R = M / (b_P(H) − b_X(H))` printed with its paired `t`; staking it in place of `M` is the lead's | sections 3.6, 9 (item 9) |
| Order with BEATQ-1 not fixed; A's numbers can be printed by BEATQ-1 before BEATQ-3 freezes; the read log counts one plan | HOLES 8, RELATIONAL 9 | BEATQ-3 freezes before BEATQ-1's staked read; the A numbers BEATQ-1 prints are named; the other order makes them looked at, listed before the freeze; one read log (BEATQ-1's file) with a plan field | sections 6, 8, 9 |
| The framed process named in the goal is set aside | HOLES 13 | its `F`, `S_in` and `S_far` on seed 9 printed as description where its stride export exists | sections 2, 9 |
| The "X equal to A" nulls give LEVEL through `SE = 0`, not through the spread across seeds | RELATIONAL 7 | kept as a printout, not a gate, and said why: the rotated null (A of seed `s + 1` against A of seed `s`) is run at the real five seeds and printed beside KFAR and FFAR; gated, it would void a correct run with chance 0.1161; for CAL and MEM a cyclic rotation telescopes to `m = 0` exactly and is not run | sections 3.3, 8 |
| P and the byte table have no `M` or `Q` printed | RELATIONAL 8 | null codes 5 and 6; their `Q`, `N̄`, `M` and `R` printed beside every predictor's | sections 3.5, 3.6, 8 |
| Chances and expected answers are not locked against KD and RF totals the mend will see | RELATIONAL 10 | stated: draft 1's chances and expected answers, moved only for the answers and rules mend 1 added; no KD or RF total had been printed (section 0); any later change goes to the lead with the number seen | the paragraph after the stake block |
| The joint row says each rule reads one quantity; KFAR reads a contrast of two shares | RELATIONAL 11 | KFAR named as the one joint read (the far share against the mixture matched on the inside share) | section 4 |
| F's label-shuffle null gates nothing and its expected value is not derived | RELATIONAL 12 | `F_A` over its shuffle null's 95th percentile on every seed is a floor of the far rules (reads A only; D4 plants it); the null is exactly zero where a name's letters cost alike (R5c), and it is read by its percentile, which needs no expected value | sections 3.2, 3.3, 6 (R5c, D4), 8 |
| The position effect inside a bin is the same offset but not the same cost; it is zero for P | RELATIONAL 13 | reworded; `F` printed with eight-index bins | section 3.1 |
| Floor arithmetic: one `se` low moves a half share by 0.167, not at most 0.125; the count carries the numerator's sampling error | BARS 6 | corrected (relative error up to one third; 0.167 one way, 0.1 the other); each seed's `S_far` and `S_in` printed with its jackknife standard error | section 3.2 |
| R8c leaves `s` and `E|X − q|³` undefined and divides by `v_k = 0` | BARS 7 | BEATQ-1's definitions copied; bins with `v_k = 0` dropped | section 6 (R8c) |
| Training costs not stated; F1500 is about an hour or more a seed | BARS 8 | F1500 54 to 87 min a training (arm (a)'s 3,231.9 s and 5,229.7 s on this machine), flagged for the lead; K's from KD's log beside the cell, over an hour to the lead | section 9 |
| Figures hold for `k` = 30 alone; arm (f)'s count is at 128 positions | BARS 9 | both arm (f) figures given (1,228,800 and 1,130,880); `k` = 32 in mode 1 taken from KD's own printed line with the cell, not from the reviewer's figures, which this mend did not find in CIRISHolon's brief | section 0 |
| Staking F500 too would make eleven rules, not ten | BARS 10 | with KIN and FIN the base is ten rules; F500 beside it adds four, fourteen rules with eight paired | section 9 (item 3) |
| D5 says each share is exactly representable | BARS 11 | only 0.5 needs to be exact | section 6 (D5) |
| C4's one plant reaches the far rules alone; R8d's sign flip alone convicts, so dropping the null is untested | BARS 12 | one C4 plant a rule (FAR, HALF, IN, CAL, MEM); R8d's two faults planted apart, the second on a pair of calibrated made predictors whose nulls differ | section 6 (C4, R8d) |
| Section 0 is behind the machine (arm_b.s9 at 20:41, KD banked at 20:41, seed 1's scores at 20:04, the totals the reviewer saw) | BARS 13 | restated, with everything mend 1 looked at: the five log tails (totals and seconds), kd.rs, kproc.rs and KD's run script; no KD output exists at 21:10 UTC | section 0 |
| A's export count with the exploring seed is 24, not 20 | BARS 14 | 24 | section 9 |

## Mend 2: every item of the independent read and its fix

Draft 2 (the text read by the independent reader at commit 03d31da) is kept unchanged at
`experiments/kindscope/drafts/PREREG_BEATQ3.draft2.md`; the read is
`study/forward/beat.quality/reviews/BEATQ3_READ_1.md` (commit 89ed7c2). READ names that reader. No rule, answer, bar,
chance or expected answer was changed; every change is to a gate's criterion, a definition's order or a statement.

| hole | reviewer | fix | where |
|---|---|---|---|
| D2 asked `d_s = 0` and LEVEL; with f32 target files the five `d_s` are 2.7e-9 to 7.8e-8 and the rule step reads `t = 2.70`, INSIDE, which voids KFAR and FFAR on a correct instrument | READ 1 | the rounding bound `τ_s = c_max 2⁻²⁴ (2 / D_far + 2 r_s / D_in) + 1e-12` derived in section 3.3 from f32 storage; D2 requires `|d_s| ≤ τ_s` on every seed (5.10e-7 to 5.27e-7 on D2's costs; the five `|d_s|` reach 0.147 of it, mend 2's computation, which reproduces the reader's five values); the raw form's `t = 11.31` kept, its `|d_s|` 2.9e5 times `τ_s` or more; the prereview row D2-RAW now reads `max |d_s| / τ_s` (0.147 against the bar 1). The reader proposed `1e-6`; the derived bound is under it, so the gate is stricter than proposed | sections 3.3, 6 (D1, D2), 10 |
| R5e asked LEVEL of rounding noise; R5d's "X equal to A, LEVEL" rested on how the mixture at `λ = 1` is computed | READ 2 | R5e's criterion is `|d_s| ≤ τ_s` alone, with its plant kept (far over `τ_s`). The reader proposed `1e-8`; it has no derivation behind it, and the real files' largest target cost is not known before they are read, so the derived `τ_s`, computed from the file, is used. Section 3.3 states that the mixture at `λ = 1` returns A's values bit for bit and at `λ = 0` P's, so R5d's X equal to A gives `d_s = 0` exactly | sections 3.3, 6 (R5d, R5e) |
| R8d's second pair was a true null with independent noise gated on LEVEL (false red 0.1161); the null seed of "X equal to A" unstated | READ 3 | X equal to A takes A's own null code and seed (the same 200 draws), so `d_s = 0` exactly. The second pair is now a made uniform predictor (its `ECE` and null are 0 exactly) against P's rows, outcomes drawn from each slot's own rows, with the criterion `|m| ≤ 4 sqrt((s̄_X² + s̄_A²)(1 + 1/200)/5)`, derived from `E[d_s] = 0` and `Var(Q) = (1 + 1/200) σ²` (false red about 6e-5). The temperature-0.7 pair was replaced because with a bound on `|m|` its raw-ECE plant is not convicted with a known margin; on the uniform-and-P pair mend 2 computed `|m| = 0.00118` against the bound 0.00419, and the raw-ECE plant 0.00788 (expected 0.00912, 8.7 standard errors against the bound's 4.0) | section 6 (R8d), section 3.5 (code 8), section 7 |
| R5d's plant on K's and F1500's bases mixed in arm (a)'s rows, which has no guaranteed sign where the base beats A at second mentions | READ 4 | on K's and F1500's bases the plant is `p' = (1 − w_s) p_base + w_s` on the target at second-mention rows, `w_s = 0.05 (1 + 0.25 e_s)`: `S_in` and `λ_s` do not move and `S_far` rises on every made seed whatever the base is; the A-base form is kept | section 6 (R5d) |
| C1 required `win.u8` to equal the text for every rule but T, so it is red on every correct swap export and voids all ten rules | READ 5 | for `swap`, C1 checks the `win.u8` sha256 (4590f3c9…8c018) and `starts.u64` sha256 (456e3468…ad5b7) of the files section 0's third script writes, and that each window differs from the text only at the letters of replaced mentions; starts equal A's; a new plant, a swap export of the unswapped text | sections 0, 6 (C1) |
| C7 asked row 0 of stride windows that are target-only; C3b read index 129 at `p = 127`, `o = +1` | READ 6a, 6b | C7 reads `score400/logp.f32` and the stride rule's `logp64.f32`; C3b reads rows `p = 0 .. 126` | section 6 (C7, C3b) |
| the swap replaced 368 of the 3,296 second mentions (those with a later mention), so `G` read the cost of a random name there; the draw order unstated | READ 6c | every whole mention of a name but its last is replaced, so 2,928 second mentions (11,858 letters) keep their letters and `G` is taken over them alone; the order of windows, names, candidates and draws, one replacement a (window, name), and candidates not present in the window, stated; the builder kept verbatim in section 0 with its counts and digests | sections 0, 2 |
| K's cell not in the text; section 9 did not carry the stop | READ 7a | kept, with the reason: KD had printed its four sweeps and one of eight cells at 21:38 UTC and no held-out score of the rule, so the cell cannot be named yet. Section 2 holds the empty slot field by field, section 9 now carries "What stops the freeze", and every KD total printed by 21:38 is listed in section 0 as looked at | sections 0, 2, 9 |
| arm (a)'s shape and recipe not in the text | READ 7b | one paragraph from holon-reason-train (beat.rs, train.rs at CIRISHolon 2b5ac7977): width 192, 4 heads, feed-forward 768, 15 writes from 5 sets, the turn and its 3 scales, the 64-column position table, 1,100,035 numbers, the start, 1,500 steps of 16 windows, AdamW 0.9/0.95 with decay 0.1 on the tables, clip 1.0, `3e-3` with warm-up 100 and cosine; arm (f)'s one change named | section 2 |
| the label shuffle had no draw order and its 95th percentile no method | READ 7c | names bytewise ascending, mentions by window then start, one `rng.permutation(n)` a name a shuffle, `F` formed again, `numpy.percentile(values, 95)` (linear) in both instruments; added to the sheet's parameters | sections 3.3, 7 |
| chances said carried "where an answer kept its meaning", but the INSIDE chances crossed a changed contrast; R8f's 15 of 20 had no derived chance; the H floor of 12,000 had no reason | READ, smaller items | the paragraph after the stake block says KFAR's and FFAR's chances were carried across the change to the matched contrast, not estimated again; R8f's count stated as a **wager** in the gate and in section 5; 12,000 is half of T, where `M`'s window-sampling error is 1.22 times its value at equal sizes | stake paragraph; sections 3.6, 5, 6 (R8f) |

## Mend 3: every item of the independent read 2 and its fix

Draft 3 (the text read by the independent reader at commit 2f0fb111) is kept unchanged at
`experiments/kindscope/drafts/PREREG_BEATQ3.draft3.md`; the read is
`study/forward/beat.quality/reviews/BEATQ3_READ_2.md` (commit acb0bfc). READ2 names that reader. No rule, answer, bar,
chance or expected answer was changed; the stake block is byte-identical to draft 3's. Each gate fix was formed first
on made data in the file types the plan names (f32 files where it says files, f64 arrays where it says memory), green on
a correct instrument and red on its plant, by scripts mend 3 ran and did not keep; their numbers are in the gates.

| hole | reviewer | fix | where |
|---|---|---|---|
| K's cell is empty; a diverged cell is a real case; totals printed since 21:38 not listed | READ2 1 | the rule now says a cell whose held-out score is not finite is no candidate. The cell is still not named: /home/user/runs/kd/heldout_6000.txt did not exist at mend 3's looks (22:11 to 22:45 UTC), so section 2 keeps its slot with the times and "What stops the freeze" holds. Every total printed since mend 2 is listed in section 0 with its file and sha256 (KD's five new scores, KN's three tables of nine, KP's bands, F2's five seeds, arm (f) at 500 steps, the training lines of x9-f-1500.log) | sections 0, 2, 9 |
| C4 red on a correct instrument: P in the X slot read as an f32 file | READ2 2 | P in the X slot is the instrument's own f64 array, bit for bit, never a file; A in the X slot is the same f64 array as the A slot. Reproduced first: P as an f32 file reads `S_in = 9.5e-12`, `S_far = 6.4e-8`, `λ = 5.7e-12` on made data (red at 1e-12), P's array reads 0.0, 0.0 and 0.0 exactly; the bound an f32 file would need is stated (`c_max 2⁻²⁴ / D_in`, `2 c_max 2⁻²⁴ / D_far`) | section 6 (C4) |
| D4's zero-denominator cases red or reading rounding noise | READ2 3 | D4's made costs are formed in memory in f64 after the file reader; copies of P's array give `D_far = 0` and `D_in = 0` with `se = 0` exactly, read VOID through the non-finite share (0/0 or ±∞; the floor `D ≥ 4 se` is unchanged); 1.0 and 4.0 bits as f64 values give `F_A = 0.0` and 0.0 on 20 shuffles, so `F_A` is not over its null's percentile. Reproduced first: through an f32 file the same costs give `F_A = −1.3e-15` | section 6 (D4); section 3.3's sentence on exact zeros |
| two of C4's plants cannot convict (MEM's cyclic shift; HALF on one seed's denominators); C4's five seeds unsaid | READ2 4 | MEM: the X slot's `b(T)` over windows 1 to 23,999 (`d_s = 2.2e-7` on made data; the cyclic shift reproduced at 4.4e-16); HALF: the X slot's two denominators times 1.01 (shares 0.990); C4's five seeds are A's seed-9 files taken five times with P's array, and a made A with a made P on made inputs (`+ 97`) | section 6 (C4) |
| an unproved sentence ("reads alike on any predictor whatever its total bits") | READ2 5 | cut at "arm (a)'s own gain at a seen name" | section 3.3 |
| D2's `τ_s` does not reproduce from its definition | READ2 6 | recomputed from the definition: `c_max` 3.667 to 3.793 bits, `r_s` 0.924 to 0.758, `τ_s` 4.88e-7 to 4.54e-7, largest `|d_s| / τ_s` 0.171, the raw form 3.07e5 times `τ_s` or more; the prereview row D2-RAW reads 0.171 and its plant 5.5e5 | sections 3.3, 6 (D2), 10 |
| `score400`'s starts and the stream behind T, H and R6a are not in the text | READ2 7 | `numpy.random.default_rng(20261208).choice(len(text) − 128 − 2, 400, replace=False)` written in section 2 (it gives KN's 400 starts in order, checked); the stream seed, SplitMix64, `below` and the draw, with rng.rs's commit 6eb8df14, in section 7's sheet | sections 2, 7 |
| the counted table as a predictor with known answers (the orchestrator's reading of what CIRISHolon read since round 2) | task of mend 3 | gates T5-FAR and T5-MEM, with plants, no new rule. Under the matched-mixture contrast the far rule's answer on a 5-byte reader is not fixed (two made readers read INSIDE, `d = 1.0000`, and FAR, `d = −0.7246`), so T5-FAR gates the two zeros that are fixed: one value a deep cell (name, index ≥ 5) and one value a kept letter whose 5 bytes before the swap leaves unchanged, bit for bit, with the instrument's own count reproducing the export. T5-MEM gates `M ≥ O − 4 se_D`, `O` the table's own leave-one-window-out gap (seed 9: `M` 0.1777, floor 0.1434). The export T5 needs is in section 9's requests | sections 0, 2, 5, 6, 7, 8, 9 |
| the kernel's process on a counted table and the map chosen by the byte | task of mend 3 | "What is not claimed" says KT and KG are being built, have no read and are not read here, and what a later plan needs (a cell named by a held-out rule, exports in the exchange layout) | section 9 |
| the fast predictors on or near the frontier have moved | task of mend 3 | one paragraph for the research lead (item 13): what a freeze as staked buys and does not, and three courses (freeze, hold for KT and KG, re-point); it changes no rule | section 9 |

## Mend 4: every item of the independent read 3 and its fix

Draft 4 (the text read by the independent reader at commit 8aa2f1fd) is kept unchanged at
`experiments/kindscope/drafts/PREREG_BEATQ3.draft4.md`; the read is
`study/forward/beat.quality/reviews/BEATQ3_READ_3.md` (commit c2ae70c3). READ3 names that reader. No rule, answer, bar,
chance or expected answer was changed; the stake block is byte-identical to draft 4's. Each gate fix was formed first
on made data in the file types the plan names, by scripts mend 4 ran under the slot and did not keep; their numbers are
in the gates and below. K's cell is still not named: /home/user/runs/kd/heldout_6000.txt did not exist at mend 4's
looks (23:03 and 23:32 UTC), so "What stops the freeze" holds and the list of totals is corrected now, not in the edit
that writes the cell.

| hole | reviewer | fix | where |
|---|---|---|---|
| the list of printed totals said six of KD's eight cells and named no 1,500-step score of arm (f); two KD scores, arm (f)'s finished run and KN's pursuit.txt were written before mend 3's commit and not named | READ3 1 | mend 4's entry in section 0 names each with its file, write time and sha256: KD at 6,000 steps mode 0 `n` 15 2.9270 and mode 1 2.7107; arm (f) at 1,500 steps 1.5379 (x9-f-1500.log, 2,430.6 s of training; weights not opened); KN's pursuit.txt (tables at 5 to 8 bytes cut to the arms' weight sizes), and two more KN files of the same window that mend 3 did not name, pack.txt and speed.txt. "Six" restated as eight in sections 2 and 9; item 13's K range now 2.7107 to 2.9508 and its arm (f) sentence names 1.5379, with the statement that F's chances were written before it and were not moved. The paragraph after the stake block names mend 4's look | stake paragraph; sections 0, 2, 9 (What stops the freeze, item 13) |
| R8f's plant had two readings, one of which does not convict | READ3 2 | the plant reads: each null draw takes its outcomes from A's unblurred rows and keeps the blurred rows' sums and bins. Formed on a made A of 51,200 rows of 256 written as an f32 file of natural logs and read back (`default_rng(20261224 + 95)`): correct, 19 of 20 sets read `Q < 0` (mean `−2.48e-3`), green; the plant, 15 of 20 (mean `−1.12e-3`), so on this one run the plant was not convicted, at the edge. Over the plant's 4,000 null draws a draw sits under the mean of the other 199 with share 0.544 (not one half: `ECE` is a sum of absolute values, skewed to the right, so its median sits under its mean), and the binomial chance of 15 or more of 20 at 0.544 is 0.0496: the plant is convicted with chance 0.950 on these rows; the reader's made A's gave 7 to 9 of 20. A plant not convicted stops the run (section 6), so the gate fails safe. The criterion, 15 of 20, is unchanged; a sharper criterion changes what the gate counts as caught and is the research lead's (section 9 is not edited for it at this mend) | section 6.2 (R8f, plant column) |
| the far rules' second floor had no planted fault | READ3 3 | a D4 case only that floor can void: A as in the `F_A = 0` case, P 3.5 bits at a first mention and 4.0 at a second (with D1's 3.0 on IN and 4.0 on ST and OT); its plant the shuffle floor removed. Formed in memory in f64 on the stride windows' real classes and mentions (11,942 first, 3,296 second): `F_A = 0.0`, `D_far = 0.5000000000000004`, `se = 8.9e-15` (not exactly 0, by the summation of the cell weights; the floor passes either way), `D_in = 1.5`, `se = 0.0`, 200 shuffles all 0.0 and their 95th percentile 0.0: correct, KFAR-VOID and KHALF-VOID; plant, KFAR-LEVEL and KHALF-MOST (`S_in = S_far = 1.0` with A's array in the X slot), red | sections 3.2, 6.2 (D4) |
| `n(s)` and `u(s)` undefined | READ3 4 | defined: `n(s, x)` the count of `x` after `s`, `n(s)` the sum of `n(s, x)` over `x`, `u(s)` the count of different bytes counted after `s` | section 0 (counted tables); section 7 (the counted table T5) |
| the label shuffle's generator not said to be fresh | READ3 5 | "a new generator for each predictor and seed" | section 3.3 |
| no gate checks a T export's `win.u8` against the text | READ3 6 | C1's `win.u8` clause reads "for every rule but `swap`". Formed on made T files (24,000 starts in TinyStories-valid, `win.u8` the text's bytes at each start): green; the same starts with windows read one byte on: red | section 6.2 (C1) |
| C3 and C7 said every predictor; A16 and T5 export no `score400` | READ3 7 | C3 reads every predictor that exports `score400/logp.f32`; C7 reads `score400/logp.f32` and the stride rule's `logp64.f32` of every predictor that exports each file | section 6.2 (C3, C7) |

## Mend 5: every item of the independent read 4 and its fix

Draft 5 (the text read by the independent reader at commit 36c7aa33) is kept unchanged at
`experiments/kindscope/drafts/PREREG_BEATQ3.draft5.md` (commit 5bbaa6ca); the read is
`study/forward/beat.quality/reviews/BEATQ3_READ_4.md` (commit f47f036). READ4 names that reader. No rule, answer, bar,
chance or expected answer was changed and no answer or gate was dropped; the stake block is byte-identical to draft
5's (`cmp` of the two blocks, each the lines between the first fence and its close, prints nothing). The ledger was
made and committed alone before this mend's text (commit 763a2b68).

| hole | reviewer | fix | where |
|---|---|---|---|
| K's cell unnamed: the held-out file did not exist at the read's looks | READ4, verdict | /home/user/runs/kd/heldout_6000.txt (written 23:51:47 UTC by lane/kg at 996ebaac, sha256 ae56a6be…5db3a3) opened at this mend; section 2's rule applied to its eight lines: all finite, least 2.701975402 on its line 12, mode 1, `k` 32, `p_K` 1, `n` 1, rate 1e-1, 6,000 steps, 17,728 numbers, 9,216 multiply-adds a byte, 167.6 s on seed 9; no tie (next 2.714618883). Nothing else about K moved | sections 0 (mend 5's entry), 2, 9 (What stops the freeze, costs, item 2, item 13, needs) |
| the list of totals looked at missed the two `kd-look` sweeps | READ4 1(a) | named with write times and sha256 in "The ledger"; the cell rule's rate is the four-rate sweep's whatever they hold; item 12 says a wider sweep is a change of the rule | section 0 (The ledger), section 9 (item 12) |
| the arm (f) totals of /home/user/runs/f2/scores.tsv on seeds 1 to 4 were not named | READ4 1(b) | named in mend 5's entry with the file's sha256 at this mend (d3c3d3be…3c0e5, last written 23:54:30): 1.5517, 1.5483, 1.5546, 1.5394 at 1,500 steps and 1.8408 at 500 steps for seed 1 | section 0 (mend 5's entry) |
| the list's scope unstated; KE, KC, KG and arms (b), (d), (e) totals unnamed | READ4 1(c) | the ledger (`study/forward/beat.quality/SEEN_LEDGER.md`, 189 files, made 00:01:33 UTC by /home/user/briefs/tools/seen_ledger.py, committed alone) taken in; its scope every text file under /home/user/runs; every file it lists is treated as seen, opened or not; the chances dated to draft 1 (58c6920c, 20:49:41) and mend 1 (03d31dad, 21:22:55), 2 ledger files before and 187 after, the first after pair.txt at 21:28:33; the ledger made again and committed alone immediately before the freeze is asked, the freeze commit changing only the status lines; a file on it that reads a state, chart or per-position file of seeds 1 to 5 stops the freeze ask and goes to the lead | section 0 (The ledger), section 9 (What stops the freeze) |
| R8f's plant convicted with chance 0.950 and was not convicted on mend 4's run | READ4 2 | 100 made sets; green at 75 or more reading `Q < 0`, red under 75; a false red `Σ_{i≤74} C(100,i) 0.95^i 0.05^{100−i} = 2.73e-12`, a missed plant `Σ_{i≥75} C(100,i) 0.544^i 0.456^{100−i} = 1.72e-5` (mend 5's exact sums, equal to the read's); the share on real rows stays a wager; section 5's label restated | sections 5, 6.2 (R8f) |
| "mend 4 looked at the totals mend 3's list left out" | READ4 3 | the paragraph after the stake block restated: the chances' two commit times, the first lane file on the ledger after them, mends 2 to 5 named for what each opened and the ledger for the rest | the paragraph after the stake block |
| the held-out file's path: the read saw `/home/user/runs/kg/heldout_6000.tmp` | READ4 4 | kept the path `/home/user/runs/kd/heldout_6000.txt`: the file landed there (ledger row 23:51:47; the context file's last section); the `.tmp` under kg/ was the file while it was being written. Its sha256 is written beside it | section 2 |

Sentences the ledger contradicted, or that would stop being true as CIRISHolon prints more, and their fixes:

| sentence (draft 5) | fix |
|---|---|
| "No total of the KD or RF lanes had been printed when the chances were written or moved (section 0); … mend 4 at the totals mend 3's list left out" | the two commit times (20:49:41, 21:22:55) and the first lane file after them (pair.txt, 21:28:33); mends 2 to 5 for what each opened, the ledger for the rest |
| "One item is named by CIRISHolon's side before the freeze … K's cell" and "no class split of any predictor is printed before then" | "was to be named … Mend 5 named it"; "no instrument of this plan prints a class split … before then" |
| "on this machine seed 1 of (a) and (b) is being trained again and its two scores will be read" | "was trained again … its two scores were printed at 20:04 UTC"; seeds 1 to 5 "of every arm" read for their scores alone |
| "Arm (f) has no log. Whatever total bits the KD and RF lanes print on seed 9 before the freeze are looked at, and the text names each with its file before the freeze." | "at 21:10 arm (f) had no log"; every text file under /home/user/runs before the freeze is on the ledger and treated as seen, the entries naming the files each mend opened |
| "the eight held-out scores … the file that holds them are written … before the freeze … **K's cell, as it stands at mend 4:** not named … The slot to be filled" | the cell and its fields written, with the file, its write time, sha256 and line 12 |
| "At mend 4 the slot in section 2 is empty: … did not exist" (What stops the freeze) | "Mend 5 wrote them in"; the ledger made before the freeze ask is the other condition |
| "the seconds KD's training log prints for the chosen cell on seed 9 are written beside the cell in section 2 before the freeze" | "the cell trained in 167.6 s on seed 9 … about 14 minutes of one core" for five seeds |
| item 2: "for the eight seed-9 cells scored on the 6,000-step held-out set" | "the eight seed-9 cells' held-out scores are delivered, section 2" |
| item 12: "whether KD sweeps further is CIRISHolon's, at your order" | the two `kd-look` sweeps named with their times; the rule's rate stays the four-rate sweep's |
| item 13: "KT … and KG, which have no read yet"; "freeze it as it stands once K's cell is named"; "hold it until KT and KG are read" | KG's two seed-9 totals (2.3694, 2.2098) and KT's no file, dated to the ledger of 00:01:33; "freeze it as it stands"; "hold it until KT and KG each have a cell named by a held-out rule and exports" |
| What is not claimed: "KT and KG … are being built, have no read" | "are not read by this plan; what each has printed is on the ledger" |
| needs from CIRISHolon: "each of the eight scored on 400 windows …" (owed) | "delivered, the held-out scores in /home/user/runs/kd/heldout_6000.txt" |
| T5-MEM: "K's draws are not fixed until K's cell is named" | "were not fixed until mend 5 named K's cell: at 6,000 steps they are the 96,000 draws of stream "kd windows", all of which H excludes" |

## Mend 6: every item of the independent read 5 and its fix

Draft 6 (the text read by the independent reader at commit c1e4f6bf) is kept unchanged at
`experiments/kindscope/drafts/PREREG_BEATQ3.draft6.md` (commit 7297d71); the read is
`study/forward/beat.quality/reviews/BEATQ3_READ_5.md` (commit 325c593). READ5 names that reader. No rule, answer, bar,
chance or expected answer was changed and no answer or gate was dropped; the stake block is byte-identical to draft
6's (`cmp` of the two blocks, each the lines between the first fence and its close, prints nothing). The ledger was
made again by the same command and committed alone before this mend's text (commit bc004e6f, 495 files at 01:59:37
UTC; the copy at 763a2b68 held 189 at 00:01:33); no row names a state, chart or per-position file of seeds 1 to 5.
R8f's new criterion was formed first on made rows by a script mend 6 ran under the slot and did not keep; the rows,
seeds and numbers are in the gate's row.

| hole | reviewer | fix | where |
|---|---|---|---|
| R8f's fixed count (75 of 100 sets reading `Q < 0`) is red on a correct instrument when the rows give a share near 0.6 to 0.7; mend 4's rows, behind the share 0.95, were not described | READ5 1 (blocks) | the count replaced by a criterion fixed from each set's own rows before any outcome is drawn: the predicted shift `μ_j` (the read's formula), Goldstein's remainder `ρ_j` in gate R8c's form for `ECE` and for the null, and a predicted standard deviation `σ_j` from the bins' normal covariance (at or over the independent-bins form); groups of `g` = 2 to 256 positions, the smallest `g` with `|μ̄| − ρ̄ ≥ 8 σ̄ / 10`; green when `|Q̄ − μ̄| ≤ 4 s_Q / 10 + ρ̄`; red with "no power" when no `g` reaches the bar, decided from the rows before any draw. The plant's predicted shift is 0. The made rows stated with seed and construction (the read's two shapes): at spread 3, `g` = 16, correct `|Q̄ − μ̄| = 2.77e-5` against 3.665e-4 (green), plant 8.484e-4 against 3.662e-4 (red); at spread 1 no `g` reaches the bar (`|μ̄|` under `ρ̄` at every `g`), so the gate is red before any staked read, where the read found the two instruments cannot be told apart. Mend 5's shares and chances withdrawn with the count; the made sets' seeds moved into R8f's row from the list of section 6 | sections 5 (R8f label; "blurred over groups"), 6 (seeds), 6.2 (R8f, both columns) |
| the committed ledger lists three files that no longer exist | READ5 2 (nit) | one sentence in "The ledger": the files of every committed ledger are seen together, so a file deleted between ledgers (the three named) stays on the record in the commit that listed it | section 0 (The ledger) |
| after the remade ledger, section 0's "189 files" and 763a2b68 describe the mend-5 copy | READ5 3 (nit) | kept as the read says: the rule sentence covers it; the remade ledger's commit message names both counts (495 at 01:59:37, 189 at 00:01:33) | commit bc004e6f |
