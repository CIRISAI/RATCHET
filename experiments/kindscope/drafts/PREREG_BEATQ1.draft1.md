# BEATQ-1: what F2's arms put out, and how alike their seeds are (issue 45, rows 5 to 8). DRAFT, not frozen

DRAFT, not frozen. Committed alone, before any code (`PROCESS.md`, a registration's life, step 1). Written from
`study/templates/PREREG_TEMPLATE.md`, in the form of `experiments/kindscope/PREREG_ORIGIN1.md` where the template is
silent. Step 2's reading of what is on record, which this plan stands on, is study/forward/beat.quality/READ.md at
RATCHET commit c45fbe00e0a9a306e6e46617f1d49c7a306ddc63 (called READ below).

```
task: issue #45, rows 5, 6, 7 and 8 (far context; generalise or memorise; the same structure across seeds; calibration)
experiment: kindscope.beatq1
status: DRAFT
rule.FAR.answers: FAR-A-MORE | FAR-LEVEL | FAR-A-LESS | FAR-VOID
rule.MEM.answers: MEM-A-MORE | MEM-LEVEL | MEM-A-LESS | MEM-VOID
rule.AGREE.answers: AGREE-A-MORE | AGREE-LEVEL | AGREE-A-LESS | AGREE-VOID
rule.CHANNEL.answers: CHANNEL-A-MORE | CHANNEL-LEVEL | CHANNEL-A-LESS | CHANNEL-VOID
rule.CAL.answers: CAL-A-BETTER | CAL-LEVEL | CAL-A-WORSE | CAL-VOID
rule.CALNULL.answers: CALNULL-ALL-OVER | CALNULL-SPLIT | CALNULL-ALL-UNDER | CALNULL-VOID
expected: FAR-LEVEL; MEM-LEVEL; AGREE-LEVEL; CHANNEL-LEVEL; CAL-LEVEL; CALNULL-ALL-OVER
chance.FAR-A-MORE: 0.30
chance.FAR-LEVEL: 0.50
chance.FAR-A-LESS: 0.15
chance.FAR-VOID: 0.05
chance.MEM-A-MORE: 0.10
chance.MEM-LEVEL: 0.65
chance.MEM-A-LESS: 0.20
chance.MEM-VOID: 0.05
chance.AGREE-A-MORE: 0.30
chance.AGREE-LEVEL: 0.40
chance.AGREE-A-LESS: 0.25
chance.AGREE-VOID: 0.05
chance.CHANNEL-A-MORE: 0.35
chance.CHANNEL-LEVEL: 0.40
chance.CHANNEL-A-LESS: 0.20
chance.CHANNEL-VOID: 0.05
chance.CAL-A-BETTER: 0.25
chance.CAL-LEVEL: 0.50
chance.CAL-A-WORSE: 0.20
chance.CAL-VOID: 0.05
chance.CALNULL-ALL-OVER: 0.80
chance.CALNULL-SPLIT: 0.10
chance.CALNULL-ALL-UNDER: 0.05
chance.CALNULL-VOID: 0.05
runs: 5 seeds of each of F2's arms (a) and (b), paired by seed, read once; the exploring pair (seed 9) for the gates only
rerun: python3 experiments/kindscope/beatq1.py --exports /home/user/runs/beatq1 --seeds 1,2,3,4,5 --out experiments/kindscope/beatq1_result.json
frozen at: not frozen
```

A red gate means no rule it serves is read. That rule's answer is then its `-VOID` word, recorded as
`rule.NAME: NAME-VOID` with the gate's id and the number that failed (section 6 maps gates to rules).

## 0. What is on record, read first

**Proved, and so not staked.**
- Linear CKA, `||AᵀB||²_F / (||AᵀA||_F ||BᵀB||_F)` on column-centred A and B, does not change when either set is
  multiplied by an orthogonal matrix or by a positive number, or shifted by a constant row. This is an identity
  (Kornblith, Norouzi, Lee and Hinton, "Similarity of Neural Network Representations Revisited", ICML 2019, state it;
  it follows from `(AQ)ᵀ(BR) = Qᵀ(AᵀB)R` and the Frobenius norm's invariance). So the groups of arm (a) standing
  turned one or two places do not move CKA: a permutation of the 192 numbers is orthogonal. The plan gates the
  instrument against the identity (gate R7a) and does not measure it.
- Bits a character is the logarithmic score, a strictly proper score (Good 1952; Gneiting and Raftery 2007). Its mean
  splits into a calibration term and a refinement term (DeGroot and Fienberg 1983). Row 8 reads the calibration side
  alone, so a model with lower bits is not thereby better calibrated, and an arm can win on bits and lose on row 8.
- The sum over bins of `Σp − Σy` is zero at every position (one outcome, probabilities summing to one). So an
  expected calibration error taken over all 256 outcomes in one bin is zero for every model; the bins carry the whole
  reading (plant of gate R8b).

**Measured, and on which domain.**
- ORIGIN-1 (`experiments/kindscope/PREREG_ORIGIN1.md`, frozen 2026-12-08) is **VOID as frozen**: its gradient gate
  G1 fired (`experiments/kindscope/origin_result.json`, `"void": true`). G1 fired on 9 of 12 models (READ section 1,
  from `experiments/kindscope/origin_raw.json`); `experiments/kindscope/ORIGIN1_RESULTS.md` line 11 says 7, and that
  prose does not match its own file. Every ORIGIN-1 value below is cited as a value of a run VOID as frozen, on
  GoldWorm v6's shape (6 blocks, 13 states), two seeds a condition, one machine.
- ORIGIN-1's two measures, exactly as `experiments/kindscope/origin_measure.py` computes them (READ section 1):
  `w_channel`, the Pearson correlation over the 768 hidden units of a feed-forward block of the unit's share of
  incoming weight (`|fc|` row sums) with its share of outgoing weight (`|proj|` column sums), meaned over blocks; and
  linear CKA of the states at positions 63 and 127 of the 400 scoring windows, 800 × 192.
- ORIGIN-1's values (VOID as frozen): full–full CKA 0.8933; full w_channel 0.7137 (seed 1) and 0.7618 (seed 2); the
  starts' CKA among themselves 0.74 to 0.95 (computed from `origin_raw.json` "cka" over the 12 starts, including the
  wide starts); the shuffled-weight null's 95th percentile 0.0631 and the planted channel 0.9853. The null permutes
  every element of fc and proj (the arrays are 1-D), not rows only (READ section 8, item 2).
- F2 seed 1 on the lead's first machine: (a) 1.6291 and (b) 1.6760 bits a character (issue 45, line 25). Measured
  there, one seed, read as scores only.
- torque_names (`experiments/kindscope/torque_names.py`, `experiments/kindscope/TORQUE_NOTES.md` line 20,
  EXPLORATORY, GoldWorm v6): the model's probability of a name's bytes at its recurrence, 0.34 for names never named
  in training up to 0.69 for the commonest. No frozen plan; another model; another quantity. Not used for any bar.
- Study's stores hold 0 statements for this task's neighbours (RT4, RT5, RT6, Q1; READ section 6). The clone is
  shallow; no history check was run.

**Who got there first, by name.**
- RATCHET's ORIGIN-1 for both row-7 measures and for the null and plant of `w_channel`.
- de Jong, Meigel and Rulands (Nature Communications 17:12245, 2026) for the channel measure and the claim that
  training makes channels.
- Kornblith, Norouzi, Lee and Hinton (ICML 2019) for linear CKA and its invariances. I checked that
  `origin_measure.py` lines 61 to 63 compute this form; ORIGIN-1 does not cite them, and this plan does.
- Huh, Cheung, Wang and Isola ("The Platonic Representation Hypothesis", ICML 2024) and Plato's Key's authors (Cheng,
  Liu, Sul, Baig, Yau, Ré; Hazy Research, 2026-11-25) for the question row 7 sits beside: whether models trained apart
  arrive at one structure. Row 7 reads seeds of one arm against seeds of another; it fits no key and composes none.
- Naeini, Cooper and Hauskrecht (AAAI 2015) for the expected calibration error over bins; Guo, Pleiss, Sun and
  Weinberger (ICML 2017) for its top-choice form with equal-width bins; Kull and co-authors (NeurIPS 2019) for the form
  over every class. Row 8 stakes the form over every outcome and prints the top-choice form.
- CIRISHolon's reader and brief (engine/kernel/briefs/REASON.md part 6.2, read only): the terms of a paired
  difference (`d_s`, its deviation over `n − 1`, its standard error, under / level / over at twice it), which this
  plan uses word for word; and D1's three classes of a predicted byte (inside a word: a letter after a letter; a
  word's start: a letter after a space; other), which row 5 uses word for word.
- Steele, Lea and Flood (2014) for SplitMix64, the trainer's window stream, which the instrument ports to recompute
  the drawn windows (gate R6a).

**Looked at before this plan, exactly** (the context file's list, "The models and what has been looked at"):
- Seed 1 on the lead's first machine: 1.6291 for (a) and 1.6760 for (b). On this session's machine seed 1 of (a) and
  (b) is being trained again and its two scores will be read (REASON.md part 6.2, "F2 on a second machine").
- The exploring pair, arms (a) and (b) on seed 9 (/home/user/runs/explore/arm_a.s9.1500.bin and arm_b.s9.1500.bin
  when their runs end). Instruments are built and gated on this pair. What they print on it is added to this section,
  as looked at before the freeze, by the mend (ORIGIN-1 did the same, `PREREG_ORIGIN1.md` lines 56 to 61).
- Seeds 1 to 5 of (a) and (b) on this machine: read for their scores alone until the research lead freezes this plan.
  No instrument of this side opens them before the freeze.
- ORIGIN-1's seed-9 exploration and every ORIGIN-1 number above.
- **The texts, not any model.** I counted in the scoring text (bytes 80,000,000 to 81,999,999 of TinyStories-train,
  2,000,000 bytes, sha256 325732e6…7d10d7144, checked on this machine) the classes and names this plan needs, by a
  script that reads the text alone (section 3.1). Its counts: 41,576 whole capitalised words of three letters or more;
  339 names by the rule of section 3.1; 15,942 whole occurrences of those names; on the stride rule of section 3.1
  (15,503 non-overlapping windows), 1,123,946 predicted bytes inside a word, 367,325 at a word's start and 493,113
  other (1,984,384 in all), and 11,995 first mentions (48,283 letters) and 3,296 second mentions (13,331 letters) by
  the count rule I used then (its one difference from section 3.1 is stated there). The commonest names: Lily 3,021
  occurrences, Timmy 1,040, Tom 974, Ben 874. Nothing else in TinyStories was read, and no model was run.

## 1. The question

Issue 45 (`study/forward/beat.quality/issues/RATCHET_45.md`, lines 78 to 85) asks eight questions of F2's two arms.
This plan takes the four that read what a model puts out and how alike its seeds are:

| row | issue's words (line) | this plan's rule |
|---|---|---|
| 5 | "Does it need far context?": bits a character split inside a word, at a word's start, and at a name's second mention; control the same split on (b) (l.82) | FAR |
| 6 | "Does it generalise or memorise?": the gap between training and held-out bits at equal training bytes; control (b) and a dictionary-trained arm (l.83) | MEM |
| 7 | "Is it the same structure across seeds?": ORIGIN-1's w-channel and CKA between seeds of (a), against between seeds of (b); control ORIGIN-1's values (l.84) | AGREE, CHANNEL |
| 8 | "Is it honest about what it does not know?": of the bytes given probability p, the share that occur; control (b) (l.85) | CAL, CALNULL |

Rows 1 to 4 and the claim's three clauses (l.87) are BEATQ-2's. None of rows 5 to 8 asks for a period, and this plan
reads none. The research lead's milestone ruling is stated here exactly, as the context file asks, and left to the
lead: "the beat is not the walk directly; it is the remainder at level 4 or 5" and "KEY-BEAT-1 as posed is therefore
not a task of this milestone" (`study/milestones/REASONING_TIER.md` lines 30 to 31 and 38; line 33 marks the
reading of it as the session's, for the lead to confirm). Issue 45's row 4 and the claim's third clause ask for the
fifteen steps as the law of a chart on arm (a), where the beat is built into the shape. That bears on BEATQ-2, not
on this plan.

## 2. The thing studied, and its edges

**The models.** F2's arms (a) and (b), seeds 1 to 5, trained on this session's machine by CIRISHolon's crate
holon-reason-train (example f2) with ORIGIN-1's recipe: 1,500 steps of 16 windows of 129 bytes (128 predictions),
AdamW 3e-3, warm-up 100, cosine, on TinyStories-valid.txt (19,447,282 bytes). Arm (a): width 192, 15 writes from 5
shared weight sets, the three groups of 64 turned one place at each frame's close with a learned scale a group,
1,100,035 numbers. Arm (b): the same 15 writes with their own weights and no turn, 3,201,024 numbers. The two arms of
a seed start from one stream (key "init") and draw the same windows (key "windows"). The starts are the untrained
weights of each arm and seed, drawn again from that stream.

**What is measured is the arm, not a model.** Every rule reads a quantity on each of the ten models and takes the
difference of the two arms seed by seed. A rule's answer is about arm (a) against arm (b) at this size, this recipe
and these seeds. By M-ONE-MODEL-DELTA, (a) beyond (b) is reported as "(a) beyond arm (b)", never as "the beat
improves quality".

**Edges.**
- Bits a character is bits per byte in every code path here (as in ORIGIN-1 and the trainer). The scoring text is
  ASCII except a few bytes; no rule reads characters as anything but bytes.
- The models are trained on TinyStories-valid and scored on a part of TinyStories-train. Rows 5 and 8 read the
  scoring text, so they read a model on text of one family that it never trained on. Row 6 reads three sets of windows
  and separates the file shift from memorisation (section 3.2).
- The state read in row 7 is the stream before the read-out's norm (stage 15). It is one state, at two positions, on
  400 windows.

**The files** (written by CIRISHolon's exporter f2r; the context file's section "The files the two sides meet in").
For a model and a window rule, a directory holds `manifest.json`, `win.u8` (N × 129 bytes), `logp.f32` (N × 128 ×
256, natural log, row p the distribution over byte p + 1) or its target-only form (N × 128, the log-probability of
byte p + 1 alone), and stage files `stage_SS.f32` (N × 128 × 192). The directory layout this plan reads is
`/home/user/runs/beatq1/<arm>.s<seed>[.start]/<rule>/`. The exporter options this plan needs that the context file
does not list are in section 9.

**Window rules.**
- `score400`: ORIGIN-1's 400 scoring windows. Rows 7 and 8, and gates C3 and C5.
- `stride:0:129:15503`: the 15,503 non-overlapping windows that tile the scoring text from byte 0 (15,503 × 129 =
  1,999,887 bytes). Row 5. Chosen so the class of second mentions is large enough: on the 400 scoring windows the
  text count gives about 3,296 × 400 / 15,503 = 85 second mentions, on this rule 3,296.
- `train:SEED` over draw indices `3 j`, `j = 0 .. 7,999` (8,000 of the run's 24,000 draws, spread evenly over the
  1,500 steps; draw index = step × 16 + slot). Row 6's set T.
- A list of starts in TinyStories-valid (row 6's set H, built by the rule of section 3.2).

**Common terms, used by every paired rule.** For a quantity `Q` read on each model, the seed's difference is
`d_s = Q_a(s) − Q_b(s)` (or the reverse, as each rule states), `s = 1 .. 5`. Its mean `m` is over the five seeds, its
standard deviation `sd` divides by `n − 1 = 4`, and its standard error is `SE = sd / √5`. The ratio is `t = m / SE`.
The answer is one-sided when `t > 2` or `t < −2`, and LEVEL when `−2 ≤ t ≤ 2`. If `SE = 0`, the answer is LEVEL when
`m = 0` and one-sided by the sign of `m` otherwise. These are REASON.md part 6.2's terms.

**What twice the standard error means at five seeds.** When every seed's difference is drawn from one normal law
with mean zero, `t` follows Student's law with 4 degrees of freedom. Then `P(|t| > 2) = 0.1161` and each side
0.0581, from the closed form `F(t) = 1/2 + t (t² + 6) / (2 (t² + 4)^1.5)` for 4 degrees of freedom.

**The family.** Five rules read a paired difference against twice its standard error: FAR, MEM, AGREE, CHANNEL, CAL.
(AGREE's standard error is a jackknife; simulated under four noise structures its two-sided rate when nothing differs
is 0.032 to 0.115, at or under 0.1161; section 3.3.) If every true difference is zero and the five read independent
noise, the chance that at least one leaves LEVEL by luck is `1 − (1 − 0.1161)^5 = 0.46`, and the expected count that
do is `5 × 0.1161 = 0.58`. What the plan does about it: each rule is read alone, in its own words. Beside the answers
the results print each rule's `t`, its two-sided chance under the 4-degree law, the count of the five that left
LEVEL, and these two family figures. No sentence of the results joins answers of two rules into one statement, and a
single one-sided answer among the five is reported with the 0.46 beside it. The bar is not raised, so that the words
match CIRISHolon's part 6.2; whether to raise it is a question for the lead (section 9).

**H-POWER, in terms the run prints.** For a paired rule the run prints `m`, `sd` and `SE`. The bar is `2 SE = 0.894
sd`. A true mean difference of `1.30 sd` is found one-sided with chance 0.80, and of `3 SE` with chance 0.82
(simulated, 400,000 draws of five normal seeds; the table is in section 3.0). So a LEVEL answer is reported as "no
difference larger than about `1.3 sd` is seen at five seeds", with `sd` in the quantity's own unit. Each rule's plant
(the prereview blocks) shows that the rule returns each of its answers at `n = 5`.

## 3. The rules

### 3.0 The power table (simulated before any read; five seeds, normal per-seed differences)

| true mean difference, in units of `SE = sd/√5` | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| chance of the right one-sided answer | 0.236 | 0.546 | 0.822 | 0.958 | 0.994 |
| chance of the wrong one-sided answer | 0.007 | 0.0004 | 0.00001 | 0 | 0 |

### 3.1 FAR: does arm (a) gain more than arm (b) from a name it has seen (row 5)

**Files.** For each model, `stride:0:129:15503/win.u8` and its target-only log-probabilities.

**Bits.** At window `w`, predicted index `j = 1 .. 128` (the byte `win[w, j]`, predicted at row `p = j − 1`),
`bits(w, j) = −logp_target[w, j − 1] / ln 2`, summed in f64.

**Classes of the predicted byte, from the window's bytes alone.** Letter means an ASCII letter (`A`–`Z`, `a`–`z`).
Inside a word: `win[j]` is a letter and `win[j − 1]` is a letter. A word's start: `win[j]` is a letter and
`win[j − 1]` is the space byte 0x20. Other: every other predicted byte. The three partition the 15,503 × 128 =
1,984,384 predictions (gate R5a).

**Names.** A name is a byte string of three or more letters, the first upper case and the rest lower case, that
occurs at least once in the scoring text as a whole word (no letter before it or after it) in mid-sentence: the
byte before it is one space, and the byte before that space is a lower-case letter or a comma. The list is formed
once from the whole scoring text (339 names, counted above). Of the text, nothing else enters the rule.

**Mentions in a window.** A token is a maximal run of letters in `win[w, 0 .. 128]`. A token is whole in the window
when it starts at index `s ≥ 1` and ends before index 129 (its last letter at an index ≤ 127, so a non-letter follows
inside the window). A mention is a whole token that is a name. All of a mention's letters are predicted (indices
`s .. e − 1` lie in 1 .. 127). A mention is a **second mention** when the same name occurs as a whole token earlier in
the window (its last letter before `s`). It is a **first mention** when the name's byte string does not occur at all
in `win[w, 0 .. s − 1]`. A mention with only a cut or partial earlier occurrence (for example the name starting at
index 0) is neither, and is left out. The text count above used one rule that differs: it called every mention with
no earlier whole occurrence a first mention. The run counts by this section's rule and prints its counts.

**The quantity.** Position-matched saving at a seen name, for model X:
`F_X = Σ_k w_k (b1_X,k − b2_X,k)`, where `k = 0 .. 7` are the bins of 16 predicted indices (`k = (j − 1) // 16`),
`b1_X,k` and `b2_X,k` are the mean bits a letter over the letters of first and of second mentions whose index falls in
bin `k`, and `w_k` is the share of second-mention letters in bin `k`. A bin with second-mention letters and no
first-mention letters is dropped and the weights are formed again over the rest (the count dropped is printed). The
matching removes what position in the window gives every byte, so `F_X` reads what the earlier mention gives.

**The rule.** `d_s = F_a(s) − F_b(s)`, the common terms of section 2. FAR-A-MORE when `t > 2`: arm (a) saves more
at a seen name than arm (b). FAR-A-LESS when `t < −2`. FAR-LEVEL otherwise. FAR-VOID when a gate it serves is red
(C1 to C5, R5a to R5c, S1) or fewer than five seed pairs have files that pass C1.

**Why the bar sits where it does.** Twice the standard error of the paired difference is CIRISHolon's part 6.2 bar
and the issue's; it is set from no reading. What it can see is section 2's H-POWER. As a scale, not a bar: the
seed spread of overall bits in ORIGIN-1 was 0.006 (1.6569 against 1.6509, VOID as frozen); the spread of `F` across
seeds is unread.

**Printed beside the answer, as description (no rule).**
- The table of bits by class for each model, mean bits per predicted byte in each of inside, start, other, first-
  mention letters and second-mention letters; for each class (a)'s lead `L_c(s) = B_b,c(s) − B_a,c(s)` with its mean,
  `sd`, `SE` and `t`. Where the lead sits (start against inside, `L_start − L_inside`) is printed with its `t` and is
  not staked: the issue names no direction for it, and a sixth paired rule raises the family figure to 0.52.
- The base rates (M-BASE-RATE-OMITTED): the count and share of each class; the bits a character of a byte-pair table
  counted on TinyStories-valid (each count plus one half) in each class, as the counting floor.
- A label-shuffle null for `F` on each model (M-TAG-AS-PROPERTY): 200 shuffles of the first/second label among the
  mentions (a mention's letters stay together), its 95th percentile beside `F_X`.
- The count of distinct names among second mentions, `F_X` with every name weighted alike (names with at least 5
  second mentions), and `F_X` without "Lily" (KS-ONE-WORD-PAIR: one name is 3,021 of 15,942 occurrences).
- `F_X` without the position matching, and split into the first letter of a mention and the rest.

### 3.2 MEM: does arm (a) hold its training windows more than arm (b) (row 6)

**Three sets of windows for the models of seed `s`** (both arms of a seed share them).
- **T**, trained: `train:SEED` at draw indices `3 j`, `j = 0 .. 7,999`. Each was drawn once in training. The windows
  are 129 bytes of TinyStories-valid.
- **H**, held out from the same file: the candidate starts `129 i`, `i = 0 .. 150,749` (all below 19,447,282 − 516,
  the trainer's draw range). They are taken in the order of `numpy.random.default_rng(20261224).permutation(150750)`,
  and a candidate is kept when it lies at least 129 bytes from every one of the seed's 24,000 drawn starts (no byte
  shared with any drawn window). The first 8,000 kept form H. By the count of draws a candidate is kept with chance
  `exp(−24,000 × 257 / 19,446,766) = 0.728`, so about 109,700 candidates qualify and 8,000 are taken.
- **S**, the scoring windows: `score400`, in another file.

**Bits on a set.** `b_X(W)` = the mean over the set's windows of the window's mean bits over its 128 predictions,
the trainer's own form of the score.

**The quantities.** The memorisation gap `M_X(s) = b_X(H) − b_X(T)`. The shift `b_X(S) − b_X(H)` (printed).

**The rule.** `d_s = M_a(s) − M_b(s)`. MEM-A-MORE when `t > 2`: arm (a)'s gap is larger. MEM-A-LESS when `t < −2`.
MEM-LEVEL otherwise. MEM-VOID when a gate it serves is red (C1 to C5, R6a, R6b, S1) or fewer than five seed pairs pass.

**What size the instrument sees.** Each T window was drawn once among 3,072,000 predictions from a 19,447,282-byte
file, so the gap expected is small. Two sizes are printed: on each model, the window-sampling standard error of `M`,
`sqrt(var_H / 8,000 + var_T / 8,000)` with the per-window variances; and across seeds, section 2's bar. Gate R6b
plants a memoriser of known size on the exploring pair and the instrument must return it to 1e-9.

**Each arm's own gap.** Printed with its mean, `sd` and `SE` over seeds, not staked: the issue asks for the gap
against its control, which is MEM.

**Printed beside it.** `M_X` by quarter of the run (T split by draw index into four quarters of 2,000); the shift
for each model; and the dictionary-trained arm. That arm is CIRISHolon's D1 (arms (a) and (b), seed 1, on a walk of
Webster's dictionary, scored on the scoring windows by D1's classes; REASON.md part 6.2). This plan reads it from
CIRISHolon's results and prints it as a row with its source; it is one seed and no rule.

### 3.3 AGREE: is training's agreement between seeds of (a) larger than between seeds of (b) (row 7)

**Files.** For each of the ten trained models and the ten starts, `score400/stage_15.f32` (and `stage_11.f32`,
printed only). The state set of a model is the 400 windows' states at positions 63 and 127, stacked: X of 800 × 192.

**Stage 15** is the stream the read-out sees, before its norm. At stage 15 neither arm stands turned (the context
file's file section; the three turns of (a) bring the groups back). ORIGIN-1 read the state after 11 of 12 writes;
stage 11 (after 11 of 15 writes) is printed beside it, with (a)'s groups standing two places on, which does not move
CKA (section 0).

**The quantity.** `A` = the mean linear CKA over the ten pairs of trained (a) seeds; `A0` the same over the ten pairs
of (a)'s starts; `B` and `B0` the same for (b). The gain made by training,
`G = (A − A0) − (B − B0)`. Raw agreement `A − B` is printed beside it.

Why the gain and not the raw agreement: ORIGIN-1's starts agreed among themselves at 0.74 to 0.95 (VOID as frozen),
and (a)'s start writes one 64-column position table into all three groups where (b)'s has 192 columns, so the starts
of the two arms need not agree alike. The raw `A − B` would carry that difference of shape at the start.

**The standard error.** Pairs share models, so they are not independent. The delete-one-seed jackknife: `G_(i)` is
`G` formed without seed `i` in either arm (six pairs each), and `SE = sqrt((4/5) Σ_i (G_(i) − mean G_(·))²)`. `t =
G / SE`. Simulated, under `CKA_ij = μ + u_i + u_j + e_ij` for each of the four sets with (spread of `u`, spread of
`e`) = (0.01, 0.01), (0.02, 0.005), (0, 0.01), (0.01, 0): the two-sided rate of `|t| > 2` when nothing differs is
0.094, 0.114, 0.032 and 0.115 (20,000 draws each).

**The rule.** AGREE-A-MORE when `t > 2`: training makes the seeds of (a) agree more than the seeds of (b). AGREE-A-LESS
when `t < −2`. AGREE-LEVEL otherwise. AGREE-VOID when a gate it serves is red (C1 to C5, R7a, R7b, R7f, S1) or fewer
than five seed pairs and their starts pass.

**The null expectation (KS-NULL-EXPECTATION).** CKA of two unrelated state sets is not zero at this size. For two
independent isotropic sets of n = 800 rows and p = 192 columns, `E[CKA] ≈ p / (n + p) = 0.1935` (from
`E||AᵀB||² = n p²` and `||AᵀA||_F ≈ n sqrt(p (1 + p/n))`); simulated, 20 pairs, mean 0.1934, spread 0.0011. Every
CKA is printed beside this floor (gate R7b).

**Printed beside it.** `A`, `A0`, `B`, `B0`, raw `A − B` with its jackknife `SE`; the mean CKA over the 25 cross-arm
pairs of trained models; every pair's value; the same at stage 11; ORIGIN-1's full–full 0.8933 (v6 shape, two seeds,
VOID as frozen) as the issue's named control. No F2 model can be placed in ORIGIN-1's matrix: its weights are not
kept (READ section 1).

### 3.4 CHANNEL: does arm (a) make stronger channels than arm (b) (row 7)

**Files.** The HRT1 weight files of the ten trained models and the ten starts, in the tensor order of CIRISHolon's
beat.rs `tensors` (checked by gate R7e).

**The quantity.** For a feed-forward set, `fc` is 768 × 192 (row u: hidden unit u's incoming weights) and `proj`
192 × 768 (column u: its outgoing weights). `in_u = Σ_i |fc[u, i]| / Σ |fc|`, `out_u = Σ_i |proj[i, u]| / Σ |proj|`,
and `channel` = the Pearson correlation of `in` and `out` over the 768 units, as `origin_measure.py` computes it. An
arm's value `c_X(s)` is the mean over its feed-forward sets: (a) has two (sets 1 and 3, each used in three frames),
(b) has six (sets 1, 3, 6, 8, 11 and 13).

**The rule.** `d_s = c_a(s) − c_b(s)`. CHANNEL-A-MORE when `t > 2`. CHANNEL-A-LESS when `t < −2`. CHANNEL-LEVEL
otherwise. CHANNEL-VOID when a gate it serves is red (C1, C4, R7c, R7d, R7e, S1) or fewer than five seed pairs pass.

**Printed beside it.** Every set's channel; (b)'s sets grouped by their place in the frame (1, 6, 11 and 3, 8, 13)
beside (a)'s 1 and 3; the starts' values; ORIGIN-1's full models 0.7137 and 0.7618 (v6 shape, mean over 6 blocks,
VOID as frozen).

### 3.5 CAL and CALNULL: of the bytes given probability p, the share that occur (row 8)

**Files.** For each trained model, `score400/logp.f32` and `win.u8`.

**The form staked: every outcome.** Every pair (window, row p, byte v) of the 400 × 128 = 51,200 positions and 256
bytes has `P = exp(logp)` in f64 and `Y = 1` when `v = win[w, p + 1]`, else 0. Bin `k = min(floor(20 P), 19)`: twenty
equal-width bins on [0, 1]. `ECE_X = (1 / 51,200) Σ_k |Σ_{pairs in k} (P − Y)|`: the miscount of occurrences a
position, summed over bins. It reads the issue's words, "of the bytes given probability p, the share that occur",
for every byte. Its range is 0 to 2.

**The form printed: top choice.** At each position the byte of largest `P` (the lowest byte on a tie); fifteen
equal-width bins; `ECE_top = Σ_k (n_k / 51,200) |mean P_k − share correct_k|` (Guo and co-authors' form). The
reliability tables of both forms are printed for every model.

**CAL.** `d_s = ECE_b(s) − ECE_a(s)`. CAL-A-BETTER when `t > 2`: arm (a) is calibrated better than arm (b).
CAL-A-WORSE when `t < −2`. CAL-LEVEL otherwise. CAL-VOID when a gate it serves is red (C1 to C5, R8a to R8c, S1) or
fewer than five seed pairs pass.

**The sampling null for one model.** 200 draws. In draw `r` the outcome at each position is drawn from the model's
own distribution: `u` from `numpy.random.default_rng(20261224 + 1000 × arm + seed).random((200, 51200))` (arm 0 for
(a), 1 for (b)), the outcome the first byte whose cumulative `P` in byte order reaches `u`. The same `ECE` is formed
with those outcomes; the null's 95th percentile is `numpy.percentile(values, 95)` (linear). Its expected value is
derived before it is read (KS-NULL-EXPECTATION): with `q_k(pos)` the sum of `P` over the bytes of bin `k` at a
position and `v_k = Σ_pos q_k (1 − q_k)`, `E0 = (1/51,200) Σ_k sqrt(2 v_k / π)` (each bin's sum is a sum of
independent Bernoulli outcomes, one a position; normal law for its absolute value). Gate R8c holds the simulated mean
to `E0`.

**CALNULL.** `k` = the count of the ten trained models whose `ECE` is over its own null's 95th percentile.
CALNULL-ALL-OVER when `k = 10`. CALNULL-ALL-UNDER when `k = 0`. CALNULL-SPLIT when `1 ≤ k ≤ 9`. CALNULL-VOID as CAL.
If every model were calibrated, each would land under its 95th percentile with chance 0.95, and all ten with chance
`0.95^10 = 0.60`: CALNULL-ALL-UNDER is then the likeliest answer, not a certainty, and the results say so.

## 4. The three relational rows

| | answer | by what proof or measurement |
|---|---|---|
| one thing or the set | The set. Every rule reads five seeds of each arm, paired, and its answer is about the arm. Within a model, each quantity is over a stated set: all mention letters of 15,503 windows (FAR), 8,000 + 8,000 windows (MEM), the ten pairs of an arm's seeds (AGREE), every feed-forward set (CHANNEL), all 13,107,200 pairs (CAL). No answer is read from one model, one window or one set | by construction of the quantities in section 3; measured |
| which reader, kept or fresh | Kept. Rows 5, 6 and 8 read the model's own read-out (its log-probabilities); no reader is fitted. Row 7's CKA is a fixed formula on the states and its channel a fixed formula on the weights; neither fits anything | by construction; no fit appears in section 3 |
| the joint measured or not | Not measured, and not claimed. Each rule reads one quantity. No rule and no sentence of the results joins rows 5 to 8, or joins them to the claim's clauses (rows 1 to 4, BEATQ-2) | stated in section 9, "what is not claimed"; the results' independent reader checks it |

## 5. Labels

- Every answer FAR, MEM, AGREE, CHANNEL, CAL and CALNULL, whichever comes true, is **measured**, on this domain: F2's
  arms (a) and (b), seeds 1 to 5, 1,500 steps of ORIGIN-1's recipe on TinyStories-valid, trained by holon-reason-train
  at the commit the exporter's manifest names, on this session's machine (4-core x86-64, f32); read on the scoring text
  (bytes 80,000,000 to 81,999,999 of TinyStories-train) and, for MEM, on windows of TinyStories-valid; at the windows
  and stage section 3 names. A LEVEL answer is measured too: it says no difference larger than the printed bar was seen
  at five seeds, and does not say the arms are alike.
- A `-VOID` answer is measured as a fact about the run (which gate, which number) and says nothing about the arms.
- The CKA invariances, the zero of one-bin calibration error, and the propriety of the log score are **proved**
  (section 0) and are gated, not measured.
- The derived null expectations (`p/(n+p)`, `E0`) are derived; the simulated rates (0.032 to 0.115, the power table)
  are simulations of a model of the noise, and are printed as such.
- ORIGIN-1's values stay measured on their own domain and VOID as frozen; this plan neither raises nor corrects them.
- What the descriptions print (section 3, "printed beside") is measured and carries no answer word.

## 6. Gates and their plants

Every gate runs on the exploring pair (seed 9) and on made inputs before any read of seeds 1 to 5, and again in the
staked run where it reads the staked files (C1 to C5, R6a, R7d, R7e, R7f, R8c, S1). A plant is caught when its gate is
red. A gate that does not convict its plant is a missing test, and the run does not start.

| gate | serves | numeric criterion | the planted fault it must catch, by an error in what it breaks |
|---|---|---|---|
| C1 files | all | every file's sha256 equals the manifest's; the manifest's weights sha256 equals the weights file's; its text sha256 is the scoring text's (325732e6…) or TinyStories-valid's (94e43181…); for every window, `win.u8` equals the text's bytes at its start (starts recomputed: `score400` by NumPy, stride by formula, T by the port of gate R6a, H from the list) | one byte of a `logp.f32` flipped; one window of `win.u8` shifted by one byte; a seed-2 manifest beside seed-1 files |
| C2 rows sum to one | all | for every row of every full `logp.f32`, `|Σ_v exp(logp) − 1| ≤ 2.0e-5`. Derived: the f32 sum of 256 terms inside the log-softmax is off by at most 255 u relative (u = 2⁻²⁴), which shifts every logp alike; rounding of each logp adds at most 40 u (entries under e⁻⁴⁰ add nothing); `295 u = 1.76e-5` | one window's logp multiplied by 1.001 (the row sum moves by about 0.001 times the row's entropy); logits written in place of logp |
| C3 bits match the trainer | all | the instrument's bits a character on `score400` equals the trainer's printed four-decimal score within `5.2e-5` (half a unit of the fourth decimal, plus `2e-6` for f32 rounding of each target logp summed in f64); and the target-only file equals the full file's target column bit for bit | the row read as the distribution over byte p instead of p + 1 (off by one position) |
| C4 identity floor (M-FLOOR-UNSTAKED) | all paired | each paired rule run with arm (a)'s files as both arms gives `|d_s| ≤ 1e-12` for every seed | one arm's class map taken at index j + 1 instead of j |
| C5 the models learned | all | every trained model reads below 3.0 bits a character on `score400` (ORIGIN-1's G2; the byte table reads 4.44) | a start's files offered as a trained model's (it reads near 8 bits) |
| R5a classes partition | FAR | the three classes, each formed from its own definition, are disjoint and their counts sum to N × 128 | "other" defined as "not a letter" (letters after punctuation fall in no class; the sum falls short) |
| R5b mention finder | FAR | on a made text of 40 windows with planted names (first and second mentions, a name cut at the window's end, a name at index 0, a partial earlier occurrence), the counts of first and second mentions and their letters equal the planted counts exactly | a finder that counts a token ending at index 128 (cut at the window's end) as whole |
| R5c position matching | FAR | on a made target file where a first-mention letter at index j costs `1 + j/128` bits and a second-mention letter `j/128`, `F = 1` within 1e-12 | the instrument without the matching (it reads `F ≠ 1`, since the two kinds of mention sit at different indices) |
| R6a the drawn windows | MEM | the instrument's port of SplitMix64, `stream_seed` and `below` (CIRISHolon rng.rs) gives the exporter's starts for every T window of the seed; and every H start lies at least 129 bytes from every one of that seed's 24,000 drawn starts | H built against seed 2's draws for seed 1 (overlaps are found) |
| R6b planted memoriser | MEM | on a copy of the exploring arm (a)'s T file with each target probability replaced by `(1 − w) P + w` (w = 0.05), the instrument's `M` rises by the bits the made file itself loses on T, within 1e-9 | T and H swapped in the instrument (it reads the rise with the wrong sign) |
| R7a CKA identity | AGREE | for X the exploring arm (a)'s stage-15 set, `CKA(X, X)` and `CKA(X, 3 X Q + 1 mᵀ)` (Q a seeded random orthogonal 192 × 192, m a seeded constant row) equal 1 within 1e-9 | CKA without column centring (the shifted copy reads under 1) |
| R7b CKA floor | AGREE | 20 pairs of independent seeded normal sets of 800 × 192: mean CKA within 0.01 of `p/(n + p) = 0.1935` | the numerator not squared (`||AᵀB||_F` in place of its square) |
| R7f stage 15 is the read-out's | AGREE | the instrument's own read-out (the final norm and the tied byte table, in f64) on stage 15 gives the exporter's logp within 1e-3 nats in every row | stage 14 offered as stage 15 |
| R7c channel null and plant | CHANNEL | on each arm's seed-9 start: the null of 200 draws (a random feed-forward set, every element of fc and of proj permuted) has 95th percentile below 0.1; the plant (76 units, fc rows × 3 and proj columns × 3, in every set) reads at least 0.3 (on paper 0.985: section 10) | out-share taken from fc in place of proj (the null reads 1) |
| R7d starts near zero | CHANNEL | the mean channel over the ten starts is within ±0.1 of zero (ORIGIN-1's G4) | the trained weights offered as the starts |
| R7e tensor map | CHANNEL | each HRT1 file's tensor count and lengths equal beat.rs `tensors` for its arm: (a) 25 tensors, 1,100,035 numbers; (b) 64 tensors, 3,201,024 numbers; and the sets read as feed-forward have lengths 147,456 and 147,456 | a reader whose set index is off by one (it reads an attention table as fc; the length check fails) |
| R8a calibrated made model | CAL, CALNULL | 20 made sets, each the exploring arm (a)'s `score400` probabilities with outcomes drawn from them (seeded): at least 15 of 20 read under their null's 95th percentile (if the instrument is right, fewer than 15 has chance 0.0003 by the binomial law) | the outcome read at `win[p]` instead of `win[p + 1]` |
| R8b planted temperature | CAL, CALNULL | the same made outcomes with the probabilities at temperature 1.5 (logp / 1.5, normalised again): all 20 read over their null's 95th percentile | an ECE over one bin (it reads zero for every model: section 0) |
| R8c null expectation | CAL, CALNULL | on every model, the null's simulated mean is within 10 % of `E0` | the null drawn from the uniform law over 256 bytes in place of the model's |
| S1 two instruments | all | the second instrument (section 7) agrees on every per-model number: bits, class means, `F`, `M`, CKA, channel and `ECE` within 1e-8 absolute (f64 sums over the same f32 inputs differ by order of summation, at most about `10⁷ × 1.1e-16 × the sum`), the null's 95th percentile within 1e-6, and every class and mention count exactly | the second instrument fed the exploring pair's files for one model (the counts agree and the bits do not) |

Reads of seeds 1 to 5 are counted (G-SECOND-READ): the instrument appends one line to
`experiments/kindscope/beatq1_reads.jsonl` for each file it opens, and the results print the count. The staked run
opens each file once; the second instrument opens each once more for S1, to compute the same numbers, not to retest.

## 7. The second instrument

A separate author, started outside the repository, builds `experiments/kindscope/beatq1_b.py` from the sheet
`experiments/kindscope/beatq1_sheet.md`. The sheet holds no value and does not state any rule under test: no bar, no
answer word, no `t`, no expected value. It holds:

- **File formats.** `manifest.json` fields; `win.u8` (N × 129 u8); full `logp.f32` (N × 128 × 256 f32 LE, row p over
  byte p + 1); target-only form (N × 128 f32 LE); `stage_SS.f32` (N × 128 × 192 f32 LE); HRT1 ("HRT1", u32 count,
  then u32 length and f32s for each tensor) with the tensor order and names of beat.rs `tensors`; the window rules
  `score400`, `stride:START:STRIDE:COUNT`, `train:SEED` over a draw-index stride, and a list of starts.
- **Quantities, as formulas.** Bits of a prediction; the three classes; the name rule and the list it gives; tokens,
  whole tokens, first and second mentions; `F` with the eight position bins and the dropped-bin rule; the window-mean
  bits of a set; the H-candidate rule and its permutation seed; `M` and the shift; linear CKA with column centring;
  the 800 × 192 state set (positions 63 and 127); the channel of a feed-forward set and the sets of each arm; `ECE`
  over all outcomes with twenty bins; `ECE_top` with fifteen; the null's draw rule and seeds; `E0`.
- **Parameters.** The seeds 1 to 5 and 9; the window rules; stage 15 and stage 11; 200 draws; the seeds 20261224 and
  `20261224 + 1000 × arm + seed`; the bin edges.
- **Output names.** One JSON file, keyed `<arm>.s<seed>` and `<arm>.s<seed>.start`, with the fields `bits_score400`,
  `class_bits.{inside,start,other,first,second}`, `class_counts`, `F`, `F_unmatched`, `bits_T`, `bits_H`,
  `bits_S`, `M`, `stage15_cka.<other model>`, `stage11_cka.<other model>`, `channel.set<k>`, `channel_mean`, `ece_all`,
  `ece_top`, `null_p95`, `null_mean`, `E0`.

The rules (section 3), the pairing, `t` and the answers are formed by the first instrument alone from these numbers,
once S1 holds.

## 8. Lessons that apply

| misfit | what it says | what in this plan stops it |
|---|---|---|
| M-PLANT-OBS | plant on this carrier before reporting absence | every rule's gates plant on F2's own files (the exploring pair's): R5c, R6b, R7a, R7c, R8a, R8b; a LEVEL answer is read only with those green |
| M-ONE-MODEL-DELTA | beating one baseline earns "beats that baseline" | section 2: every answer is "(a) beyond arm (b)"; no answer is read as "the beat improves quality" |
| H-POWER | a null at the real sample size must return the other outcome | section 2 and 3.0: the bar in the run's own `sd`; the prereview plants show each rule returning each answer at n = 5 |
| M-BASE-RATE-OMITTED | an accuracy carries its base rate and a permutation null | FAR prints class counts, shares, the byte-pair floor and a label-shuffle null; CAL prints each model against its sampling null |
| M-TAG-AS-PROPERTY | a probe carries a random-label control | FAR's label-shuffle null of first and second mentions |
| M-FLOOR-UNSTAKED | every difference has an identity floor on the same instrument | gate C4 |
| KS-NULL-EXPECTATION | a null's expected value is derived before it is staked | CKA's floor `p/(n+p)` (R7b); `E0` for the calibration null (R8c); the jackknife's rate simulated (3.3) |
| KS-ONE-WORD-PAIR | a pooled effect can be one pair counted many times | FAR prints the distinct names, the name-weighted `F` and `F` without Lily |
| G-SECOND-READ | a test set read twice is not a test | seeds 1 to 5 opened once by the staked run; reads counted in a log; the exploring pair is listed as looked at |
| M-DEVICE-CLASS | the device class is part of the artifact | the results record the machine, the dtype (f32 files, f64 sums) and the exporter's commit |
| KS-EXACT-ZERO-ACROSS-BATCH | an exact-zero bar across batch layouts reads summation noise | C4's floor is 1e-12, not 0, and S1's tolerances are derived from summation order |
| KS-DIRECT-ONLY, KS-PRICE-NOT-COST, G-REBUILT-AFTER-REMOVAL | causal claims need the full network and a realised intervention | this plan makes no causal claim and removes nothing; row 2's removal is BEATQ-2's |
| M-LONE-READ-FOR-A-JOINT, M-READER-LEFT-OUT, M-JOINT-NOT-MEASURED (CIRISHolon conformance/gravity/MISFITS.md lines 96 to 98) | one chart at one stage, a fresh fit, a joint unmeasured | section 4: the set, the kept reader, no joint claimed |

## 9. What would stop the run, and what goes back to the research lead

**What stops the run.** A red gate stops the rules it serves (section 6) and they read `-VOID`; the gate's failure is
not mended by an edit, only by an amendment committed alone before any rerun, saying what had been seen. Fewer than
five seed pairs with passing files stops every rule. A result that is not one of the answers written here goes to the
lead before anything is written.

**Each run's cost** (the exporter at about 0.04 s a window on this machine; the instrument reads in minutes):

| run | windows a model | models | each run | all of them |
|---|---|---|---|---|
| `score400`, full logp, target-only, stages 11 and 15 | 400 | 10 trained, 10 starts, 4 exploring | 16 s | 6.4 min |
| `stride:0:129:15503`, target-only | 15,503 | 10 trained, 2 exploring | 10.3 min | 124 min |
| T and H, target-only | 16,000 | 10 trained, 2 exploring | 10.7 min | 128 min |
| the instrument (both instruments, every rule, the nulls) | | | under 10 min | under 20 min |

No single run is over an hour. The exports together are about 4.3 hours of one core, in 44 runs, and about 3.3 GB on
disk (full logp of `score400` 52 MB a model; two stages 79 MB a model; the target-only files 8 MB each).

**For the research lead.**
1. The task line names "issue #45, rows 5 to 8": no RT task in `study/questions.json` names F2 or issue 45. Whether
   these questions go in that file is yours.
2. Five seeds with twice the standard error leave LEVEL by luck with chance 0.116 a rule and 0.46 for at least one of
   five. The plan keeps CIRISHolon's bar and prints the family figures. A stricter bar (for example `t` beyond 2.78,
   0.05 two-sided at 4 degrees) or more seeds is your call.
3. AGREE stakes the gain made by training, `(A − A0) − (B − B0)`, and prints the raw `A − B`. The issue's words
   ("between seeds of (a), against between seeds of (b)") read as the raw form; the plan proposes the gain because the
   two arms' starts differ in shape.
4. CAL stakes calibration over every outcome (the issue's words) and prints the top-choice form. The opposite choice is
   yours to make before the freeze.
5. The exports total about 4.3 core-hours over 44 runs, none over an hour. Whether to queue them beside the training
   runs is yours.
6. ORIGIN-1's results prose says G1 fired on 7 of 12 models; its file says 9 of 12 (READ section 1). A correction is a
   new record, and it is yours.
7. The milestone ruling and issue 45's row 4 (section 1) bear on BEATQ-2, not on this plan; the ruling is yours.

**What the plan needs from CIRISHolon's side** (exporter options the context file does not list): a target-only
log-probability file; `train:SEED` over a stride of draw indices; a rule from a list of starts in a file; the start
offset of every window written with every rule (`starts.u64`); every file's sha256 in `manifest.json`, and the
holon-reason-train commit; an export from a model's start, drawn again with the seed's "init" stream, with its HRT1
file written; a chosen subset of stages (11 and 15) in place of all sixteen; the trained weights of seeds 1 to 5 and
9 for both arms, with each run's printed score line kept.

**What is not claimed.**
- That arm (a) reasons better or worse than arm (b). Rows 5 to 8 read output and agreement; the claim's clauses are
  BEATQ-2's.
- Anything beyond arm (b) as the baseline (M-ONE-MODEL-DELTA): arms (c), (d), (e), (f) are not read here.
- Anything at another size, recipe, step count, text or machine.
- That a LEVEL answer shows the arms alike.
- That lower bits means better calibration, or the reverse.
- That a name's second mention measures far context in general: it is one kind of far context, on one text.
- Any reading of ORIGIN-1's values as F2's control in a test: they are printed as the issue's named control, on
  another shape, VOID as frozen.
- Any period, chart, key or law.

## 10. The draft's own arithmetic (read by `Audit/prereview_check.py`)

The paired stakes are on `t = m / SE` (AGREE's on the jackknife `t`); their tables give the centre of each
hypothesis, and section 3.0 gives the chance of crossing a bar. The plants are made five-seed sets: per-seed
differences `δ + σ e_s` with `e = (−1, −0.5, 0, 0.5, 1)`, so `sd = 0.7906 σ`, `SE = 0.35355 σ`, and with `σ = 0.01`,
`δ = 0.02` gives `t = 5.657`. For FAR and MEM the made set runs the whole instrument: arm (a)'s exploring files serve
as both arms, and the planted shift `δ_s` is added to the bits of (a)'s second-mention letters (FAR) or taken from
the bits of (a)'s T windows (MEM), so `d_s = δ_s` exactly. For CHANNEL and CAL the made per-model values enter the
rule step. AGREE's plant: trained (a) pairs `0.80 + 0.01 (e_i + e_j)`, (a)'s starts 0.50, (b)'s trained 0.70, (b)'s
starts 0.50: `G = 0.10`, jackknife `SE = 0.00707`, `t = 14.14`. CALNULL's plant: ten copies of the exploring arm
(a) at temperature 1.5. The channel plant's paper value: 76 of 768 units (share f = 0.099) scaled by 3 in both shares;
the indicator's variance `4 f (1 − f) = 0.357`; a row sum of 192 half-normal values has relative spread
`0.603 / (0.798 √192) = 0.0545`, so the noise's variance is `(1 + 8 f) × 0.0545² = 0.0053`, and the correlation is
`0.357 / (0.357 + 0.0053) = 0.985` (ORIGIN-1 read 0.9853 on v6's start).

```prereview
[
{"kind": "stake", "id": "FAR", "quantity": "t of d_s = F_a(s) - F_b(s), five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "FAR-A-MORE", "lo": 2.0}, {"name": "FAR-A-LESS", "hi": -2.0}],
 "separates": [["no difference", "a saves more"], ["no difference", "a saves less"], ["a saves more", "a saves less"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "a saves more", "label": "true mean 4 SE", "reads": 4.0, "expect": "FAR-A-MORE"},
           {"hypothesis": "a saves less", "label": "true mean -4 SE", "reads": -4.0, "expect": "FAR-A-LESS"}]},
{"kind": "plant", "id": "P-FAR-UP", "stake": "FAR", "lands": 5.657, "must": "FAR-A-MORE"},
{"kind": "plant", "id": "P-FAR-DOWN", "stake": "FAR", "lands": -5.657, "must": "FAR-A-LESS"},
{"kind": "plant", "id": "P-FAR-ZERO", "stake": "FAR", "lands": 0.0, "must": {"lo": -1.0, "hi": 1.0}},
{"kind": "stake", "id": "MEM", "quantity": "t of d_s = M_a(s) - M_b(s), five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "MEM-A-MORE", "lo": 2.0}, {"name": "MEM-A-LESS", "hi": -2.0}],
 "separates": [["no difference", "a holds more"], ["no difference", "a holds less"], ["a holds more", "a holds less"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "a holds more", "label": "true mean 4 SE", "reads": 4.0, "expect": "MEM-A-MORE"},
           {"hypothesis": "a holds less", "label": "true mean -4 SE", "reads": -4.0, "expect": "MEM-A-LESS"}]},
{"kind": "plant", "id": "P-MEM-UP", "stake": "MEM", "lands": 5.657, "must": "MEM-A-MORE"},
{"kind": "plant", "id": "P-MEM-DOWN", "stake": "MEM", "lands": -5.657, "must": "MEM-A-LESS"},
{"kind": "stake", "id": "AGREE", "quantity": "jackknife t of G = (A - A0) - (B - B0)",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; the jackknife's rate is simulated in section 3.3",
 "regions": [{"name": "AGREE-A-MORE", "lo": 2.0}, {"name": "AGREE-A-LESS", "hi": -2.0}],
 "separates": [["no difference", "a agrees more"], ["no difference", "a agrees less"], ["a agrees more", "a agrees less"]],
 "table": [{"hypothesis": "no difference", "label": "true gain difference 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "a agrees more", "label": "true 4 SE", "reads": 4.0, "expect": "AGREE-A-MORE"},
           {"hypothesis": "a agrees less", "label": "true -4 SE", "reads": -4.0, "expect": "AGREE-A-LESS"}]},
{"kind": "plant", "id": "P-AGREE-UP", "stake": "AGREE", "lands": 14.14, "must": "AGREE-A-MORE"},
{"kind": "plant", "id": "P-AGREE-DOWN", "stake": "AGREE", "lands": -14.14, "must": "AGREE-A-LESS"},
{"kind": "stake", "id": "CHANNEL", "quantity": "t of d_s = c_a(s) - c_b(s), five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "CHANNEL-A-MORE", "lo": 2.0}, {"name": "CHANNEL-A-LESS", "hi": -2.0}],
 "separates": [["no difference", "a stronger"], ["no difference", "a weaker"], ["a stronger", "a weaker"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "a stronger", "label": "true mean 4 SE", "reads": 4.0, "expect": "CHANNEL-A-MORE"},
           {"hypothesis": "a weaker", "label": "true mean -4 SE", "reads": -4.0, "expect": "CHANNEL-A-LESS"}]},
{"kind": "plant", "id": "P-CHANNEL-UP", "stake": "CHANNEL", "lands": 5.657, "must": "CHANNEL-A-MORE"},
{"kind": "plant", "id": "P-CHANNEL-DOWN", "stake": "CHANNEL", "lands": -5.657, "must": "CHANNEL-A-LESS"},
{"kind": "stake", "id": "CAL", "quantity": "t of d_s = ECE_b(s) - ECE_a(s), five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "CAL-A-BETTER", "lo": 2.0}, {"name": "CAL-A-WORSE", "hi": -2.0}],
 "separates": [["no difference", "a better"], ["no difference", "a worse"], ["a better", "a worse"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "a better", "label": "true mean 4 SE", "reads": 4.0, "expect": "CAL-A-BETTER"},
           {"hypothesis": "a worse", "label": "true mean -4 SE", "reads": -4.0, "expect": "CAL-A-WORSE"}]},
{"kind": "plant", "id": "P-CAL-UP", "stake": "CAL", "lands": 5.657, "must": "CAL-A-BETTER"},
{"kind": "plant", "id": "P-CAL-DOWN", "stake": "CAL", "lands": -5.657, "must": "CAL-A-WORSE"},
{"kind": "stake", "id": "CALNULL", "quantity": "count of the ten trained models over their own null's 95th percentile",
 "margin": 0.4, "margin_reason": "the count is a whole number; an edge half way between two counts is 0.5 from both, and 0.4 is under that",
 "regions": [{"name": "CALNULL-ALL-UNDER", "hi": 0.5}, {"name": "CALNULL-ALL-OVER", "lo": 9.5}],
 "separates": [["calibrated", "miscalibrated"]],
 "table": [{"hypothesis": "calibrated", "label": "every model under its p95", "reads": 0, "expect": "CALNULL-ALL-UNDER"},
           {"hypothesis": "miscalibrated", "label": "every model over its p95", "reads": 10, "expect": "CALNULL-ALL-OVER"},
           {"hypothesis": "mixed", "label": "half over", "reads": 5, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-CALNULL-TEMP", "stake": "CALNULL", "lands": 10, "must": "CALNULL-ALL-OVER"},
{"kind": "stake", "id": "R7c-PLANT", "quantity": "w_channel of a start with the planted channel (gate R7c)",
 "margin": 0.05, "margin_reason": "the spread of a start's channel is about 1/sqrt(768) = 0.036; 0.05 is over it",
 "regions": [{"name": "SEEN", "lo": 0.3}],
 "separates": [["planted", "unplanted"]],
 "table": [{"hypothesis": "planted", "label": "76 units scaled by 3", "reads": 0.985, "expect": "SEEN"},
           {"hypothesis": "unplanted", "label": "a start", "reads": [-0.1, 0.1], "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-R7c", "stake": "R7c-PLANT", "lands": 0.985, "must": "SEEN"},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "FAR": ["FAR-A-MORE", "BETWEEN", "FAR-A-LESS"]},
 "branches": [{"id": "FAR-VOID", "when": {"gate": ["fail"]}},
              {"id": "FAR-A-MORE", "when": {"gate": ["pass"], "FAR": ["FAR-A-MORE"]}},
              {"id": "FAR-LEVEL", "when": {"gate": ["pass"], "FAR": ["BETWEEN"]}},
              {"id": "FAR-A-LESS", "when": {"gate": ["pass"], "FAR": ["FAR-A-LESS"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "MEM": ["MEM-A-MORE", "BETWEEN", "MEM-A-LESS"]},
 "branches": [{"id": "MEM-VOID", "when": {"gate": ["fail"]}},
              {"id": "MEM-A-MORE", "when": {"gate": ["pass"], "MEM": ["MEM-A-MORE"]}},
              {"id": "MEM-LEVEL", "when": {"gate": ["pass"], "MEM": ["BETWEEN"]}},
              {"id": "MEM-A-LESS", "when": {"gate": ["pass"], "MEM": ["MEM-A-LESS"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "AGREE": ["AGREE-A-MORE", "BETWEEN", "AGREE-A-LESS"]},
 "branches": [{"id": "AGREE-VOID", "when": {"gate": ["fail"]}},
              {"id": "AGREE-A-MORE", "when": {"gate": ["pass"], "AGREE": ["AGREE-A-MORE"]}},
              {"id": "AGREE-LEVEL", "when": {"gate": ["pass"], "AGREE": ["BETWEEN"]}},
              {"id": "AGREE-A-LESS", "when": {"gate": ["pass"], "AGREE": ["AGREE-A-LESS"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "CHANNEL": ["CHANNEL-A-MORE", "BETWEEN", "CHANNEL-A-LESS"]},
 "branches": [{"id": "CHANNEL-VOID", "when": {"gate": ["fail"]}},
              {"id": "CHANNEL-A-MORE", "when": {"gate": ["pass"], "CHANNEL": ["CHANNEL-A-MORE"]}},
              {"id": "CHANNEL-LEVEL", "when": {"gate": ["pass"], "CHANNEL": ["BETWEEN"]}},
              {"id": "CHANNEL-A-LESS", "when": {"gate": ["pass"], "CHANNEL": ["CHANNEL-A-LESS"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "CAL": ["CAL-A-BETTER", "BETWEEN", "CAL-A-WORSE"]},
 "branches": [{"id": "CAL-VOID", "when": {"gate": ["fail"]}},
              {"id": "CAL-A-BETTER", "when": {"gate": ["pass"], "CAL": ["CAL-A-BETTER"]}},
              {"id": "CAL-LEVEL", "when": {"gate": ["pass"], "CAL": ["BETWEEN"]}},
              {"id": "CAL-A-WORSE", "when": {"gate": ["pass"], "CAL": ["CAL-A-WORSE"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "CALNULL": ["CALNULL-ALL-UNDER", "BETWEEN", "CALNULL-ALL-OVER"]},
 "branches": [{"id": "CALNULL-VOID", "when": {"gate": ["fail"]}},
              {"id": "CALNULL-ALL-UNDER", "when": {"gate": ["pass"], "CALNULL": ["CALNULL-ALL-UNDER"]}},
              {"id": "CALNULL-SPLIT", "when": {"gate": ["pass"], "CALNULL": ["BETWEEN"]}},
              {"id": "CALNULL-ALL-OVER", "when": {"gate": ["pass"], "CALNULL": ["CALNULL-ALL-OVER"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "R7c-PLANT": ["SEEN", "BETWEEN"]},
 "branches": [{"id": "R7c-RED-GATE", "when": {"gate": ["fail"]}},
              {"id": "R7c-SEEN", "when": {"gate": ["pass"], "R7c-PLANT": ["SEEN"]}},
              {"id": "R7c-MISSED", "when": {"gate": ["pass"], "R7c-PLANT": ["BETWEEN"]}}]},
{"kind": "numbers", "cited": [
 {"value": "0.8933", "find": "0.89327", "source": "experiments/kindscope/origin_result.json"},
 {"value": "0.7137", "find": "0.71368", "source": "experiments/kindscope/origin_raw.json"},
 {"value": "0.7618", "find": "0.76177", "source": "experiments/kindscope/origin_raw.json"},
 {"value": "0.9853", "find": "0.98533", "source": "experiments/kindscope/origin_result.json"},
 {"value": "0.0631", "find": "0.06306", "source": "experiments/kindscope/origin_result.json"},
 {"value": "1.6291", "source": "study/forward/beat.quality/issues/RATCHET_45.md"},
 {"value": "1.6760", "source": "study/forward/beat.quality/issues/RATCHET_45.md"},
 {"value": "19,447,282", "source": "experiments/kindscope/PREREG_ORIGIN1.md"},
 {"value": "0.1161", "source": "derived: Student's law, 4 degrees, P(|t| > 2) from F(t) = 1/2 + t(t^2+6)/(2(t^2+4)^1.5)"},
 {"value": "0.46", "source": "derived: 1 - (1 - 0.1161)^5"},
 {"value": "0.1935", "source": "derived: p/(n+p) with n = 800, p = 192"},
 {"value": "0.728", "source": "derived: exp(-24000 x 257 / 19446766)"},
 {"value": "1.76e-5", "source": "derived: 295 x 2^-24"},
 {"value": "339", "source": "derived: count in the scoring text by section 3.1's name rule, this plan's look at the text"},
 {"value": "3,296", "source": "derived: count in the scoring text on stride:0:129:15503, this plan's look at the text"}]},
{"kind": "new_files", "paths": ["experiments/kindscope/beatq1.py", "experiments/kindscope/beatq1_b.py",
  "experiments/kindscope/beatq1_sheet.md", "experiments/kindscope/beatq1_result.json",
  "experiments/kindscope/beatq1_reads.jsonl", "experiments/kindscope/BEATQ1_RESULTS.md"]}
]
```
