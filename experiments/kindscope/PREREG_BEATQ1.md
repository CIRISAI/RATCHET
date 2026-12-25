# BEATQ-1: what F2's arms put out, and how alike their seeds are (issue 45, rows 5 to 8). FROZEN 2026-12-25 on the research lead's word (the text is mend 7)

DRAFT, not frozen. Committed alone, before any code (`PROCESS.md`, a registration's life, step 1). Mend 1 (step 4):
every hole the three readers found is mapped to its fix in the section "Mend 1". Mend 2: every point the independent
reader of mend 1 left open (`study/forward/beat.quality/reviews/BEATQ1_READ_1.md`) is mapped to its fix in the section
"Mend 2". Mend 3: every point the independent reader of mend 2 left open
(`study/forward/beat.quality/reviews/BEATQ1_READ_2.md`) is mapped to its fix in the section "Mend 3". Mend 4: every point the independent reader of mend 3 left open
(`study/forward/beat.quality/reviews/BEATQ1_READ_3.md`) is mapped to its fix in the section "Mend 4". Mend 5: every point the independent reader of mend 4 left open
(`study/forward/beat.quality/reviews/BEATQ1_READ_4.md`) is mapped to its fix or kept, with the reason, in the section "Mend 5". Mend 6: every point the independent reader of mend 5 left open
(`study/forward/beat.quality/reviews/BEATQ1_READ_5.md`) is mapped to its fix in the section "Mend 6". Mend 7: every point the independent reader of mend 6 left open
(`study/forward/beat.quality/reviews/BEATQ1_READ_6.md`) is mapped to its fix in the section "Mend 7", with the
ledger of section 0. Draft 1 is kept unchanged at `experiments/kindscope/drafts/PREREG_BEATQ1.draft1.md` (commit
19af3e0e06169a7784f0e3789c810d0b1ea981d9) with the three reviews in `study/forward/beat.quality/reviews/`; draft 2
(mend 1 as the reader read it) at `experiments/kindscope/drafts/PREREG_BEATQ1.draft2.md`; draft 3 (mend 2 as the
second reader read it) at `experiments/kindscope/drafts/PREREG_BEATQ1.draft3.md`; draft 4 (mend 3 as the third reader
read it) at `experiments/kindscope/drafts/PREREG_BEATQ1.draft4.md`; draft 5 (mend 4 as the fourth reader read it) at
`experiments/kindscope/drafts/PREREG_BEATQ1.draft5.md`; draft 6 (mend 5 as the fifth reader read it) at
`experiments/kindscope/drafts/PREREG_BEATQ1.draft6.md`; draft 7 (mend 6 as the sixth reader read it) at
`experiments/kindscope/drafts/PREREG_BEATQ1.draft7.md`. Written from
`study/templates/PREREG_TEMPLATE.md`, in the form of `experiments/kindscope/PREREG_ORIGIN1.md` where the template is
silent. Step 2's reading of what is on record, which this plan stands on, is `study/forward/beat.quality/READ.md`, git
blob 1ba566b4aa657ed95db8e02bf26ee4d2d230216f, first committed at RATCHET commit
c45fbe00e0a9a306e6e46617f1d49c7a306ddc63 on branch claude/beat-quality-45 and brought onto this plan's branch, the
same blob, in its own commit before this mend (called READ below), with the script that makes this plan's counts of
the texts (section 0).

```
task: issue #45, rows 5, 6, 7 and 8 (far context; generalise or memorise; the same structure across seeds; calibration)
experiment: kindscope.beatq1
status: FROZEN 2026-12-25 on the research lead's word ("Yes proceed", to the question whether to freeze BEATQ-1 and BEATQ-3 as written and queue BEATQ-1's 60 exports); the text is mend 7, read "freeze" by the independent reader of mend 7 (study/forward/beat.quality/reviews/BEATQ1_READ_7.md)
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
rerun: bash experiments/kindscope/beatq1_exports.sh && python3 experiments/kindscope/beatq1.py --exports /home/user/runs/beatq1 --seeds 1,2,3,4,5 --out experiments/kindscope/beatq1_result.json
frozen at: 2026-12-25 04:37 UTC, by the commit that carries this line; its parent, af95cf002d8070ac60fe7ab53cfbabd67f0c847b, holds the ledger made again before the freeze was asked
```

A red gate means no rule it serves is read. That rule's answer is then its `-VOID` word, recorded as
`rule.NAME: NAME-VOID` with the gate's id and the number that failed. Each rule of section 3 lists its gates one by
one, and section 6's column "serves" names the same sets; the two are one map. In every rule
of section 3 the `-VOID` condition is checked first; the other answers are read only when it does not hold. Each
rule's `-VOID` condition also holds when any value it reads (a per-model value, `d_s`, `m`, `SE`, `t` when it is
formed, or for CALNULL an `ECE` or a 95th percentile) is not a finite number (section 2, common terms). `t` is formed
only when `SE > 0`; when `SE = 0` the `SE = 0` sentence of section 2 decides the answer and no `t` is read, so the
empty plants (both slots the same files, every `d_s` exactly 0) read LEVEL.

**What is fixed by this text, and when.** The quantities, forms, classes, bars, chances and expected answers are those
of this text, and of the research lead's rulings on section 9's items, taken before the freeze. The instruments are
built after the freeze (`PROCESS.md`, a registration's life, steps 6 and 7), so no instrument of this side prints a
staked quantity on any model before then; what CIRISHolon's side prints is on the ledger (section 0). What the instruments print on the exploring pair when they are built is listed in the results as looked
at before the staked read. A change after the freeze is an amendment and names the value seen.

## 0. What is on record, read first

**Proved, and so not staked.**
- Linear CKA, `||AᵀB||²_F / (||AᵀA||_F ||BᵀB||_F)` on column-centred A and B, does not change when either set is
  multiplied by an orthogonal matrix or by a positive number, or shifted by a constant row. This is an identity
  (Kornblith, Norouzi, Lee and Hinton, "Similarity of Neural Network Representations Revisited", ICML 2019, state it;
  it follows from `(AQ)ᵀ(BR) = Qᵀ(AᵀB)R` and the Frobenius norm's invariance). The turn of arm (a) is a permutation of
  the three groups followed by a learned scale a group (CIRISHolon beat.rs, `nx[g2] = sc[g2] * mid[g]`). CKA is
  invariant to the permutation; it is not invariant to unequal group scales, and the scales are part of the state.
  At stage 15 no group stands displaced, but writes made at different frames carry different products of the scales,
  so nothing here removes them. The plan gates the instrument against the identity (gate R7a) and does not measure it.
- Bits a character is the logarithmic score, a strictly proper score (Good 1952; Gneiting and Raftery 2007). Its mean
  splits into a calibration term and a refinement term (DeGroot and Fienberg 1983). Row 8 reads the calibration side
  alone, so a model with lower bits is not thereby better calibrated, and an arm can win on bits and lose on row 8.
- The sum over bins of `Σp − Σy` is zero at every position (one outcome, probabilities summing to one, as they do once each row is divided by its own sum: section 3.5). So an
  expected calibration error taken over all 256 outcomes in one bin is zero for every model; the bins carry the whole
  reading (plant of gate R8b).
- For a calibrated model the outcomes are drawn from the model's own law, so the expected value of its `ECE` equals
  the expected value of its sampling null's `ECE` exactly. That is why CAL stakes `ECE` less the null's mean
  (section 3.5): the floor of a raw `ECE` depends on the model's sharpness.
- For a sum `S` of independent centred terms with variance `v`, `|E|S| − sqrt(2 v / π)| ≤ Σ E|X_i|³ / v`
  (Goldstein, "Bounds on the constant in the mean central limit theorem", Annals of Probability 38, 2010: the L1
  distance to the normal law is at most `Σ E|X_i|³ / σ³`, and `|x|` is 1-Lipschitz). Gate R8c's tolerance uses it.

**Measured, and on which domain.**
- ORIGIN-1 (`experiments/kindscope/PREREG_ORIGIN1.md`, frozen 2026-12-08) is **VOID as frozen**: its gradient gate
  G1 fired (`experiments/kindscope/origin_result.json`, `"void": true`). G1 fired on 9 of 12 models (READ section 1,
  from `experiments/kindscope/origin_raw.json`; one reader recounted the nine by name); `experiments/kindscope/ORIGIN1_RESULTS.md`
  line 11 says 7, and that prose does not match its own file. Every ORIGIN-1 value below is cited as a value of a run
  VOID as frozen, on GoldWorm v6's shape (6 blocks, 13 states), two seeds a condition, one machine.
- ORIGIN-1's two measures, exactly as `experiments/kindscope/origin_measure.py` computes them (READ section 1):
  `w_channel`, the Pearson correlation over the 768 hidden units of a feed-forward block of the unit's share of
  incoming weight (`|fc|` row sums) with its share of outgoing weight (`|proj|` column sums), meaned over blocks; and
  linear CKA of the states at positions 63 and 127 of the 400 scoring windows, 800 × 192, centred over all 800 rows,
  in f32.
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
- The cost of an export on this machine: the reviews read 0.076 and 0.096 s a window from the two timed 25-step runs
  in /home/user/runs/eq (each run's wall time less its training, a loaded machine). Section 9's costs use 0.10 s a
  window. One export of the exploring pair is timed before the staked run and the cost restated from it.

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
  over every class. Row 8 stakes the form over every outcome, less its sampling floor, and prints the raw and
  top-choice forms.
- Goldstein (Annals of Probability 2010) for the L1 normal-approximation bound; Higham (Accuracy and Stability of
  Numerical Algorithms, 2002, chapter 3) for the f32 rounding bounds `γ_n = n u / (1 − n u)`.
- CIRISHolon's reader and brief (engine/kernel/briefs/REASON.md part 6.2, read only): the terms of a paired
  difference (`d_s`, its deviation over `n − 1`, its standard error, under / level / over at twice it), which this
  plan uses word for word; and D1's three classes of a predicted byte (inside a word: a letter after a letter; a
  word's start: a letter after a space; other), which row 5 uses word for word.
- Steele, Lea and Flood (2014) for SplitMix64, the trainer's window stream, which the instrument ports to recompute
  the drawn windows (gate R6a).

**The ledger.** `study/forward/beat.quality/SEEN_LEDGER.md` lists every text output under /home/user/runs, where
CIRISHolon's side writes, with its last write (UTC), bytes, sha256 and the first line in it that states a total. It
was made at 2026-12-24 23:17:09 UTC by `python3 -I /home/user/briefs/tools/seen_ledger.py` (106 files) and committed
alone (4b17ebc89ffd12c08d08c6e6a576671565f5a307). This plan's writers treat every file it lists as seen, whether or
not a writer opened it. The stake block's chances and expected answers are draft 1's: commit
276edfd6d121dc0a5f94b6d72b366c98d9fd81d1, committed 2026-12-24 19:42:32 UTC (git log); the kept copy of draft 1 and
drafts 2 to 7 carry the same chance and expected lines, and the block differs from draft 1's only in `rerun:` (mend 1).
Of the 106 files, 2 were written before 19:42:32 (the two timed 25-step logs under /home/user/runs/eq, 18:50:11 and
18:50:50, which this section's export cost reads) and 104 after; the first after is `/home/user/runs/kd/pair.txt`,
21:28:33. Immediately before the research lead is asked for the freeze, the ledger is made again by the same command
and committed alone; the freeze commit itself changes only the status lines. No instrument of this side prints on the
exploring pair before the freeze.

**Looked at before this plan, exactly** (the context file's list, "The models and what has been looked at", and every
file on the ledger):
- Seed 1 on the lead's first machine: 1.6291 for (a) and 1.6760 for (b).
- F2 on five seeds on this session's machine (REASON.md part 6.2, "F2 on a second machine"; the context file's section
  "What CIRISHolon has read since round 2", 22:13 UTC; logs with digests under /home/user/runs/f2/worker-logs/), 1,500
  steps, ORIGIN-1's 400 scoring windows, bits a character, seeds 1 to 5: arm (a) 1.6291, 1.6245, 1.6221, 1.6259,
  1.6486; arm (b) 1.6760, 1.6729, 1.6158, 1.6563, 1.6717; the paired difference (b) less (a) 0.0285, standard error
  0.0099, 2.87 standard errors, (a) lower on four seeds of five. Totals only, read from the trainer's printed score
  lines; no weights file, state or per-position file of seeds 1 to 5 was opened by this side before mend 7 (23:17
  UTC). No chance, expected answer or bar of this plan was moved by them: the stake block's answers, chances and
  expected answers are those of draft 1 (the seven kept drafts carry the same lines), and no bar moved at any mend.
- The other totals of that context section and of its next ("What CIRISHolon has read since round 3 began", 23:12
  UTC), seen and not used for any chance, expected answer or bar: the counted tables (KN; bits at 0 to 8 bytes of
  context, the 5-byte table under arm (a) at seed 9, 1.6379, by 0.1258); bits by place (KP) of arms (a) and (b) at
  seed 9, the exploring pair (`/home/user/runs/kn/place.txt`, lane/kn 90236eef), whose line 5 also holds arm (b) at
  seed 9, 1.6734; the kernel's process alone (KD); arm (f) at seed 9 (1.8376 at 500 steps, 1.5379 at 1,500); F2's
  totals of arms (d) and (e), of arm (b) at exploring seeds 11 and 12, and of arms (a) and (b) at 375 steps on seed 1
  (`/home/user/runs/f2/scores.tsv`); how the counts are read (KE), a match beside the table (KC), KG's bar side; and
  every other file on the ledger. Arm (a) at seed 9, 1.6379, KP's bits by place and any other ledger line that reads
  the pair are prints of CIRISHolon's side; no file of the pair was opened by this side before mend 7 (23:17 UTC).
- The exploring pair, arms (a) and (b) on seed 9: /home/user/runs/explore/arm_a.s9.1500.bin (written 2026-12-24
  19:50) and arm_b.s9.1500.bin (written 20:41). Neither had been opened by this side at mend 7 (23:17 UTC). No
  instrument of this side prints on the exploring pair before the freeze; the instruments are built and gated on this
  pair after it.
- Seeds 1 to 5 of (a) and (b) on this machine: read for their scores alone until the research lead freezes this plan.
  No instrument of this side opens them before the freeze.
- ORIGIN-1's seed-9 exploration and every ORIGIN-1 number above.
- **The texts, not any model.** I counted in the scoring text (bytes 80,000,000 to 81,999,999 of TinyStories-train,
  2,000,000 bytes, sha256 325732e6a1c58f4ddb8df8ce5e7243a6b49adb2cef6c8b35aa3caee1d10d7144, checked on this machine)
  the classes and names this plan needs, by the script `study/forward/beat.quality/beatq1_textcount.py` (committed
  beside READ; run as `python3 study/forward/beat.quality/beatq1_textcount.py SCORE VALID` with the two texts' paths;
  it reads the two texts and no model, and its header states every rule it counts by). The byte-pair recipe: counts of
  each byte pair `(b[i], b[i + 1])` over TinyStories-valid, each count plus one half, each row divided by its sum; its
  bits a character on the scoring text are the mean of `−log2 P(s[i + 1] | s[i])` over the 1,999,999 transitions of
  the scoring text read as one stream (the table conditions on the one byte before; the first byte is not scored;
  windows play no part). Its counts: 41,576 whole capitalised
  words of three letters or more; 339 names by the rule of section 3.1; 15,942 whole occurrences of those names; on
  the stride rule of section 3.1 (15,503 non-overlapping windows), 1,123,946 predicted bytes inside a word, 367,325 at
  a word's start and 493,113 other (1,984,384 in all); by section 3.1's own rule 11,942 first mentions (48,075
  letters), 3,296 second mentions (13,331 letters) and 53 mentions that are neither. Second mentions hold 245
  distinct names; 664 (name, bin) cells hold letters of both kinds, and they cover 12,468 of the 13,331
  second-mention letters. The commonest names: Lily 3,021 occurrences, Timmy 1,040, Tom 974, Ben 874. A byte-pair
  table counted on TinyStories-valid (each count plus one half) reads 3.311 bits a character on the whole scoring
  text. Gate R5c's second made file, costed by name alone (1 bit a letter for the four commonest names, 4 for every
  other), gives the name-blind `F` of draft 1 −0.0376 and the within-name `F` 0 by construction. Nothing else in
  TinyStories was read, and no model was run.

## 1. The question

Issue 45 (`study/forward/beat.quality/issues/RATCHET_45.md`, lines 78 to 85) asks eight questions of F2's two arms.
This plan takes the four that read what a model puts out and how alike its seeds are:

| row | issue's words (line) | this plan's rule |
|---|---|---|
| 5 | "Does it need far context?": bits a character split inside a word, at a word's start, and at a name's second mention; control the same split on (b) (l.82) | FAR |
| 6 | "Does it generalise or memorise?": the gap between training and held-out bits at equal training bytes; control (b) and a dictionary-trained arm (l.83) | MEM |
| 7 | "Is it the same structure across seeds?": ORIGIN-1's w-channel and CKA between seeds of (a), against between seeds of (b); control ORIGIN-1's values (l.84) | AGREE (CKA between seeds, in a form that departs from ORIGIN-1's: section 3.3); CHANNEL (the w-channel's level in each arm, not a between-seed comparison: section 3.4). Both departures go to the lead, section 9 items 3 and 4 |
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
weights of each arm and seed, drawn again from that stream; gate C6 holds the drawn-again start of seed 9 to the
trainer's own step-0 weights.

**What is measured is the arm, not a model.** Every rule reads a quantity on each of the ten models and takes the
difference of the two arms seed by seed. A rule's answer is about arm (a) against arm (b) at this size, this recipe
and these seeds. By M-ONE-MODEL-DELTA, (a) beyond (b) is reported as "(a) beyond arm (b)", never as "the beat
improves quality". Arm (a) differs from arm (b) in three things at once: the sharing of weights across writes, the
turn with its group scales, and the count of numbers (1,100,035 against 3,201,024). No answer can be laid to one of
the three; arm (e) is the run that separates the first two, and it is not read here.

**Edges.**
- Bits a character is bits per byte in every code path here (as in ORIGIN-1 and the trainer). The scoring text is
  ASCII except a few bytes; no rule reads characters as anything but bytes.
- The models are trained on TinyStories-valid and scored on a part of TinyStories-train. Rows 5 and 8 read the
  scoring text, so they read a model on text of one family that it never trained on. Row 6 reads three sets of windows
  and separates the file shift from memorisation (section 3.2).
- Every window is read from an empty context: each 128-byte window is a fresh reader, and nothing is carried between
  windows. So the farthest back row 5's earlier mention can sit is 127 bytes.
- The state read in row 7 is the stage-15 stream after the read-out's own norm `ln_f` (with its learned weight), the
  vector the tied byte table reads. It is one state, at two positions, on 400 windows.

**The files** (written by CIRISHolon's exporter f2r; the context file's section "The files the two sides meet in").
For a model and a window rule, a directory holds `manifest.json`, `win.u8` (N × 129 bytes), `starts.u64` (each
window's start offset), `logp.f32` (N × 128 × 256, natural log, row p the distribution over byte p + 1) or its
target-only form (N × 128, the log-probability of byte p + 1 alone) with the full form for the rule's first 64
windows (`logp64.f32`), and stage files `stage_SS.f32` (N × 128 × 192, or the rule's first K windows where section 6
says so). The directory layout this plan reads is `/home/user/runs/beatq1/<arm>.s<seed>[.start]/<rule>/`. The
exporter options this plan needs that the context file does not list are in section 9.

**Window rules.**
- `score400`: ORIGIN-1's 400 scoring windows, the starts drawn as `experiments/kindscope/origin_measure.py` lines 69
  and 70 draw them: `numpy.random.default_rng(20261208).choice(len − 128 − 2, 400, replace=False)`, `len` the scoring
  text's 2,000,000 bytes, each start an offset into that text and each window its 129 bytes from there. Rows 7 and 8,
  and gates C3, C5, R7f, R8a to R8e.
- `stride:0:129:15503`: the 15,503 non-overlapping windows that tile the scoring text from byte 0 (15,503 × 129 =
  1,999,887 bytes). Row 5. Chosen so the class of second mentions is large enough: on the 400 scoring windows the
  text count gives about 3,296 × 400 / 15,503 = 85 second mentions, on this rule 3,296.
- `train:SEED:0:24000`: every one of the run's 24,000 draws (1,500 steps × 16 slots; draw index = step × 16 + slot).
  Row 6's set T.
- A list of starts in TinyStories-valid (row 6's set H, built by the rule of section 3.2).

**Common terms, used by every paired rule.** For a quantity `Q` read on each model, the seed's difference is
`d_s = Q_a(s) − Q_b(s)` (or the reverse, as each rule states), `s = 1 .. 5`. Its mean `m` is over the five seeds, its
standard deviation `sd` divides by `n − 1 = 4`, and its standard error is `SE = sd / √5`. The ratio `t = m / SE` is
formed only when `SE > 0`. Then the answer is one-sided when `t > 2` or `t < −2`, and LEVEL when `−2 ≤ t ≤ 2`. If
`SE = 0`, no `t` is formed or read: the answer is LEVEL when `m = 0` and one-sided by the sign of `m` otherwise. These
are REASON.md part 6.2's terms. AGREE follows the same two branches with `G` for `m` and its jackknife `SE` (section
3.3). The order is fixed. First the finiteness check: if any per-model value, any `d_s`, `m` or `SE` (for AGREE any
pair's CKA, `G`, a `G_(i)` or `SE`) is not a finite number (NaN or an infinity), the rule reads its `-VOID` word, with
the model or seed and the quantity named; this is checked with the gates. Then the branch on `SE`: when `SE > 0`, `t`
is formed, and a `t` that is not finite also reads `-VOID`, so a non-finite `t` never falls to LEVEL; when `SE = 0`,
the `SE = 0` sentence decides. The empty plants of gates R5d, R6c, R7g, R7h and R8d (both slots the same files, every
`d_s` or every `G_(i)` exactly 0, `SE = 0`) therefore read LEVEL, as those gates require. Gate G-RULE holds each
branch.

**What twice the standard error means at five seeds.** When every seed's difference is drawn from one normal law
with mean zero, `t` follows Student's law with 4 degrees of freedom. Then `P(|t| > 2) = 0.1161` and each side
0.0581, from the closed form `F(t) = 1/2 + t (t² + 6) / (2 (t² + 4)^1.5)` for 4 degrees of freedom.

**The distribution-free reading.** Beside every paired `t` the results print the exact sign-flip p: the share of the
32 patterns of signs on the five `d_s` whose mean is at least as far from zero as `m`. At five seeds no
distribution-free reading can fall under 2/32 = 0.0625, and the results say so. AGREE prints the exact permutation p
over the 252 ways to split the ten trained models into two sets of five (each set keeping its arm's starts term);
its smallest two-sided value is 2/252.

**The family.** Five rules read a paired difference against twice its standard error: FAR, MEM, AGREE, CHANNEL, CAL.
(AGREE's standard error is a jackknife; its two-sided rate when nothing differs is 0.032 to 0.115 under the noise
models of section 3.3, at or under 0.1161.) If every true difference is zero and the five read independent noise, the
chance that at least one leaves LEVEL by luck is `1 − (1 − 0.1161)^5 = 0.46`, and the expected count that do is
`5 × 0.1161 = 0.58`. What the plan does about it: each rule is read alone, in its own words. Beside the answers the
results print each rule's `t`, its two-sided chance under the 4-degree law, its sign-flip p, the count of the five
that left LEVEL, and these two family figures. No sentence of the results joins answers of two rules into one
statement, and a single one-sided answer among the five is reported with the 0.46 beside it. The bar is not raised,
so that the words match CIRISHolon's part 6.2; whether to raise it is a question for the lead (section 9).

**H-POWER, and how an answer is reported.** Every paired answer is reported with `m ± 2.776 SE` (2.776 is the 0.975
point of Student's law at 4 degrees, so the interval is the 95 % interval when the seeds' differences are normal),
and AGREE's with `G ± 2.776 SE` on its jackknife standard error, labelled approximate. A LEVEL answer is worded: "the
mean difference lies within twice its standard error". The design's power is stated beside it, not as an
observation: the bar is `2 SE = 0.894 sd`, and a true mean difference of `1.30 sd` would be found one-sided with
chance 0.80 if the seeds' differences are normal (simulated, 400,000 draws of five normal seeds; section 3.0). AGREE's
power is simulated under its own noise models (section 3.3). Each rule's gates plant a carried difference on F2's own
files and show the rule returning A-MORE and A-LESS on them (section 6, gates R5d, R6c, R7g, R7h, R8d), and gate
G-RULE shows every rule returning each of its answers at `n = 5`.

## 3. The rules

### 3.0 The power table (simulated before any read; five seeds, normal per-seed differences)

| true mean difference, in units of `SE = sd/√5` | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| chance of the right one-sided answer | 0.236 | 0.546 | 0.822 | 0.958 | 0.994 |
| chance of the wrong one-sided answer | 0.007 | 0.0004 | 0.00001 | 0 | 0 |

### 3.1 FAR: does arm (a) gain more than arm (b) from a name it has seen (row 5)

**Files.** For each model, `stride:0:129:15503/win.u8` and its target-only log-probabilities.

**Bits.** At window `w`, predicted index `j = 1 .. 128` (the byte `win[w, j]`, predicted at row `p = j − 1`),
`bits(w, j) = −logp_target[w, j − 1] / ln 2`, every array cast to f64 before any arithmetic.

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
index 0) is neither, and is left out. On the scoring text this rule gives 11,942 first mentions, 3,296 second mentions
and 53 that are neither; the run counts again and prints its counts.

**The quantity staked: the within-name, position-matched saving at a seen name**, for model X:
`F_X = Σ_c w_c (b1_X,c − b2_X,c)`. A cell `c` is a pair (name, bin), the bins being `k = (j − 1) // 16`, eight bins of
16 predicted indices. `b1_X,c` and `b2_X,c` are the mean bits a letter over the letters of first and of second
mentions of that name whose index falls in that bin. Only cells holding letters of both kinds enter, and `w_c` is
the cell's share of the second-mention letters in the cells that enter. On the scoring text 664 cells enter and they
hold 12,468 of the 13,331 second-mention letters; the run prints both counts. The matching by name removes what a
model knows of a name before it is seen (second mentions and first mentions hold different names, and a common name
is cheap at either); the matching by bin removes what position in the window gives every byte. What is left is what
the earlier mention gives, plus a position effect inside a bin: second mentions sit later inside a bin than first
mentions, by 0.26 to 2.19 indices on the scoring text (one reviewer's count), and that stays in `F`.

**The rule.** `d_s = F_a(s) − F_b(s)`, the common terms of section 2. FAR-VOID when a gate it serves is red (C1,
C2, C3, C3b, C4, C5, C6, R5a, R5b, R5c, R5d, R7f, G-RULE, S1) or fewer than five seed pairs have files that pass C1. Otherwise FAR-A-MORE when `t > 2`:
arm (a) saves more at a seen name than arm (b). FAR-A-LESS when `t < −2`. FAR-LEVEL otherwise.

**Why the bar sits where it does.** Twice the standard error of the paired difference is CIRISHolon's part 6.2 bar
and the issue's; it is set from no reading. What it can see is section 2's H-POWER. As a scale, not a bar: the
seed spread of overall bits in ORIGIN-1 was 0.006 (1.6569 against 1.6509, VOID as frozen); the spread of `F` across
seeds is printed by no instrument of this side before the freeze.

**Printed beside the answer, as description (no rule).**
- Draft 1's name-blind form, `F` matched by bin only, for every model and as a paired difference with its `t`.
- The table of bits by class for each model, mean bits per predicted byte in each of inside, start, other, first-
  mention letters and second-mention letters; for each class (a)'s lead `L_c(s) = B_b,c(s) − B_a,c(s)` with its mean,
  `sd`, `SE` and `t`. Where the lead sits (start against inside, `L_start − L_inside`) is printed with its `t` and is
  not staked: the issue names no direction for it, and a sixth paired rule raises the family figure to 0.52.
- The base rates (M-BASE-RATE-OMITTED): the count and share of each class; the bits a character of the byte-pair
  table counted on TinyStories-valid (each count plus one half) in each class, as the counting floor.
- A label-shuffle null for `F` on each model (M-TAG-AS-PROPERTY): 200 shuffles of the first/second label among the
  mentions of one name (a mention's letters stay together), its 95th percentile beside `F_X`.
- The count of distinct names among second mentions, `F_X` with every name weighted alike (names with at least 5
  second mentions), and `F_X` without "Lily" (KS-ONE-WORD-PAIR: one name is 3,021 of 15,942 occurrences).
- `F_X` without the position matching, and split into the first letter of a mention and the rest.

### 3.2 MEM: does arm (a) hold its training windows more than arm (b) (row 6)

**Three sets of windows for the models of seed `s`** (both arms of a seed share them).
- **T**, trained: `train:SEED:0:24000`, every window the run drew. A draw's bytes can overlap another draw's: by
  the count of draws a draw shares no byte with any other with chance about 0.728, so about 27 % of T windows share
  bytes with another draw. The run counts the T windows that share a byte with another draw of the seed and prints
  `M` without them.
- **H**, held out from the same file: the candidate starts `129 i`, `i = 0 .. 150,749` (all below 19,447,282 − 516,
  the trainer's draw range). They are taken in the order of `numpy.random.default_rng(20261224).permutation(150750)`,
  and a candidate is kept when it lies at least 129 bytes from every one of the seed's 24,000 drawn starts (no byte
  shared with any drawn window). The first 24,000 kept form H. By the count of draws a candidate is kept with chance
  `exp(−24,000 × 257 / 19,446,766) = 0.728`, so about 109,700 candidates qualify and 24,000 are taken.
- **S**, the scoring windows: `score400`, in another file.

**Bits on a set.** `b_X(W)` = the mean over the set's windows of the window's mean bits over its 128 predictions,
the trainer's own form of the score.

**The quantities.** The memorisation gap `M_X(s) = b_X(H) − b_X(T)`. The shift `b_X(S) − b_X(H)` (printed).

**The rule.** `d_s = M_a(s) − M_b(s)`. MEM-VOID when a gate it serves is red (C1, C2, C3, C3b, C4, C5, C6, R6a, R6b, R6c, R7f, G-RULE, S1) or
fewer than five seed pairs pass. Otherwise MEM-A-MORE when `t > 2`: arm (a)'s gap is larger. MEM-A-LESS when
`t < −2`. MEM-LEVEL otherwise. A difference cannot be put on the sharing, the turn or the count of numbers apart
(section 2); MEM is the rule most open to the count of numbers, since (b) has three times as many to hold windows in.

**What size the instrument sees.** Each T window was drawn among 3,072,000 predictions from a 19,447,282-byte file,
so the gap expected is small; MEM-LEVEL's chance of 0.65 was set knowing that, before any look. Two sizes are
printed: on each model, the window-sampling standard error of `M`, `sqrt(var_H / 24,000 + var_T / 24,000)` with the
per-window variances; and across seeds, section 2's bar. If the window-sampling error is larger than `|m|`, the
results say that MEM-LEVEL then reads the instrument's resolution. The chance is not restated after any look. Gate R6b
plants a memoriser of known size in the output and the instrument must return it to 1e-9; gate R6c plants one a
state below and the rule must return MEM-A-MORE and MEM-A-LESS.

**Each arm's own gap.** Printed with its mean, `sd` and `SE` over seeds, not staked: the issue asks for the gap
against its control, which is MEM.

**Printed beside it.** `M_X` by quarter of the run (T split by draw index into four quarters of 6,000); `M_X` without
the overlapping T windows; the shift for each model. The dictionary-trained arm is CIRISHolon's D1 (arms (a) and (b),
seed 1, on a walk of Webster's dictionary; REASON.md part 6.2). D1 as staked there reads scoring-window bits by class;
it reads no training-against-held-out gap, so it is not a control for MEM's quantity. This plan prints D1's gap only
if CIRISHolon's side exports D1's T and H files (section 9, owed from that side); otherwise the results say that the
issue's dictionary control was not read.

### 3.3 AGREE: is training's agreement between seeds of (a) larger than between seeds of (b) (row 7)

**Files.** For each of the ten trained models and the ten starts, `score400/stage_15.f32` and the model's `ln_f`
weight and bias from its HRT1 file (and `stage_11.f32`, printed only).

**The state set.** For a model, `o = ln_f(stage 15)`, the vector the tied byte table reads (layer norm over the 192
numbers with epsilon as in beat.rs, then the learned weight and bias), at positions 63 and 127 of the 400 windows:
two blocks of 400 × 192. Each block is centred on its own column means (centring within each position), and the two
centred blocks are stacked: X of 800 × 192. The centring within a position removes the difference between the
states at positions 63 and 127, which every model carries and which CKA centred over all 800 rows would read as a
shared direction (the position-clock confound issue 45 line 89 names for the chart).

**The quantity.** `CKA(X, Y)` is linear CKA as in section 0 on these sets (the stacked set is already column-centred).
`A` = the mean CKA over the ten pairs of trained (a) seeds; `A0` the same over the ten pairs of (a)'s starts; `B` and
`B0` the same for (b). The gain made by training, `G = (A − A0) − (B − B0)`. `A0` and `B0` are AGREE's null: two
models reading the same windows share the input's byte and position structure even untrained (ORIGIN-1's starts
agreed at 0.74 to 0.95, VOID as frozen). Raw agreement `A − B` is printed beside it.

Why the gain and not the raw agreement: (a)'s start writes one 64-column position table into all three groups where
(b)'s has 192 columns, so the starts of the two arms need not agree alike. The raw `A − B` would carry that difference
of shape at the start.

**The standard error.** Pairs share models, so they are not independent. The delete-one-seed jackknife: `G_(i)` is
`G` formed without seed `i` in either arm (six pairs each), and `SE = sqrt((4/5) Σ_i (G_(i) − mean G_(·))²)`.
`t = G / SE`, formed only when `SE > 0`; when `SE = 0` the `SE = 0` sentence of section 2 decides, with `G` for
`m`. Simulated (20,000 draws each), under `CKA_ij = μ + u_i + u_j + e_ij` for each of the four sets, with
(spread of `u`, spread of `e`) = (0.01, 0.01), (0.02, 0.005), (0, 0.01), (0.01, 0), the two-sided rate of `|t| > 2`
when nothing differs is 0.094, 0.114, 0.032 and 0.115 (a reader recomputed 0.095, 0.114, 0.031, 0.116); with one
outlying seed in each set (its `u` drawn with five times the spread) at (0.01, 0.01) and (0.01, 0) the rate is 0.063
and 0.066. **AGREE's power**, simulated on the same models with a true `G` added to (a)'s trained pairs: at 2, 3 and 4
times the standard deviation of `G` when nothing differs, `t > 2` comes with chance 0.50, 0.78, 0.94 (0.01, 0.01);
0.53, 0.82, 0.95 (0.02, 0.005); 0.24, 0.49, 0.74 (0, 0.01); 0.54, 0.81, 0.96 (0.01, 0); and 0.68, 0.84, 0.92 with an
outlying seed. These are measured on the named made noise models, not on states.

**The rule.** AGREE-VOID when a gate it serves is red (C1, C2, C3, C4, C5, C6, R7a, R7b, R7f, R7g, G-RULE, S1) or fewer than five
seed pairs and their starts pass. Otherwise AGREE-A-MORE when `t > 2`: training makes the seeds of (a) agree more
than the seeds of (b). AGREE-A-LESS when `t < −2`. AGREE-LEVEL otherwise.

**The isotropic floor (KS-NULL-EXPECTATION), a check of the formula only.** CKA of two unrelated isotropic sets is
not zero at this size: for n = 800 rows and p = 192 columns, `E[CKA] ≈ p / (n + p) = 0.1935` (from
`E||AᵀB||² = n p²` and `||AᵀA||_F ≈ n sqrt(p (1 + p/n))`); simulated, 20 pairs, mean 0.1934, spread 0.0011. Gate R7b
holds the instrument to it. It is not AGREE's null; `A0` and `B0` are.

**Printed beside it.** `A`, `A0`, `B`, `B0`, raw `A − B` with its jackknife `SE`; the mean CKA over the 25 cross-arm
pairs of trained models; every pair's value; CKA at each position alone; ORIGIN-1's form (stage 15 before `ln_f`,
centred over all 800 rows) with its `G` and `t`; the same at stage 11, where (a)'s groups stand two places on (CKA is
invariant to that permutation, not to the group scales); ORIGIN-1's full–full 0.8933 (v6 shape, two seeds, VOID as
frozen) as the issue's named control. No F2 model can be placed in ORIGIN-1's matrix: its weights are not kept (READ
section 1).

### 3.4 CHANNEL: does arm (a) make stronger channels than arm (b) (row 7)

**What it reads, against the issue's words.** The issue asks for ORIGIN-1's w-channel "between seeds of (a), against
between seeds of (b)". The w-channel is a number a model; hidden units carry no correspondence between seeds, so it
has no form between two models that is ORIGIN-1's. CHANNEL stakes the w-channel's level in each arm, compared seed
by seed; it is not a reading of whether the seeds share one structure. Two between-seed readings are printed. The
departure goes to the lead (section 9, item 4).

**Files.** The HRT1 weight files of the ten trained models and the ten starts, in the tensor order of CIRISHolon's
beat.rs `tensors` (checked by gate R7e).

**The quantity.** For a feed-forward set, `fc` is 768 × 192 (row u: hidden unit u's incoming weights) and `proj`
192 × 768 (column u: its outgoing weights). `in_u = Σ_i |fc[u, i]| / Σ |fc|`, `out_u = Σ_i |proj[i, u]| / Σ |proj|`,
and `channel` = the Pearson correlation of `in` and `out` over the 768 units, as `origin_measure.py` computes it but
with every array cast to f64 first. An arm's value `c_X(s)` is the mean over its feed-forward sets: (a) has two
(sets 1 and 3, each used in three frames), (b) has six (sets 1, 3, 6, 8, 11 and 13).

**The rule.** `d_s = c_a(s) − c_b(s)`. CHANNEL-VOID when a gate it serves is red (C1, C2, C3, C4, C5, C6, R7c,
R7d, R7e, R7h, G-RULE, S1) or fewer than five seed pairs pass. Otherwise CHANNEL-A-MORE when `t > 2`. CHANNEL-A-LESS when `t < −2`.
CHANNEL-LEVEL otherwise. A difference cannot be put on the sharing, the turn or the count of numbers apart (section
2): (a)'s two sets are each trained by the sum of three uses, (b)'s six by one each.

**Printed beside it.** Every set's channel; (b)'s sets grouped by their place in the frame (1, 6, 11 and 3, 8, 13)
beside (a)'s 1 and 3, as description, not as a period; the starts' values; the between-seed spread of `c` in each arm
(its `sd` over the five seeds) and the between-seed agreement of the sorted profiles (the mean over the ten seed
pairs of an arm of the Pearson correlation of the sorted `in` shares, and of the sorted `out` shares, set by set),
both free of the order of hidden units; ORIGIN-1's full models 0.7137 and 0.7618 (v6 shape, mean over 6 blocks, VOID
as frozen).

### 3.5 CAL and CALNULL: of the bytes given probability p, the share that occur (row 8)

**Files.** For each trained model, `score400/logp.f32` and `win.u8`.

**The probabilities, normalised.** At each of the 400 × 128 = 51,200 positions the 256 values `exp(logp)` are formed
in f64 and summed in f64 in byte order, and each is divided by that sum: `P = exp(logp) / Σ_v exp(logp)`. Every
quantity of this section (`ECE`, the null's draws, `N̄`, `E0`, `K`, `ECE_top`) uses this `P`. The exported rows sum to
one only within gate C2's `2.0e-5`, and a draw with an unnormalised row would have no byte to land on when `u` is
above the row's sum; with `P` normalised, each row's sum is one within f64 rounding and the zero of section 0 holds.

**The miscount over every outcome.** Every pair (window, row p, byte v) of the 51,200 positions and 256 bytes has its
`P` and `Y = 1` when `v = win[w, p + 1]`, else 0. Bin `k = min(floor(20 P), 19)`: twenty
equal-width bins on [0, 1]. `ECE_X = (1 / 51,200) Σ_k |Σ_{pairs in k} (P − Y)|`: the miscount of occurrences a
position, summed over bins. It reads the issue's words, "of the bytes given probability p, the share that occur",
for every byte. Its range is 0 to 2.

**The sampling null for one model.** 200 draws. In draw `r` the outcome at each position is drawn from the model's
own distribution: `u` from `numpy.random.default_rng(20261224 + 1000 × arm + seed).random((200, 51200))` (arm 0 for
(a), 1 for (b); `arm` and `seed` are the model's own, read from the `arm` and seed fields of its export's
manifest.json, never the slot of the rule the model is read in, so a model's null is the same draw in either slot, in
gate C4 with (a)'s files in both slots and in the empty plants of R8d), the outcome the first byte whose cumulative normalised `P` (summed in f64 in byte order, 0 to 255)
is at least `u`; if no byte's cumulative reaches `u` (the f64 cumulative can end under one by rounding, at most about
`256 × 1.1e-16`), the outcome is the highest byte with `P > 0`. The same `ECE` is formed
with those outcomes. `N̄_X` is the mean of the 200 values and the 95th percentile is `numpy.percentile(values, 95)`
(linear). Its expected value is derived before it is read (KS-NULL-EXPECTATION): with `q_k(pos)` the sum of `P` over
the bytes of bin `k` at a position and `v_k = Σ_pos q_k (1 − q_k)`, `E0 = (1/51,200) Σ_k sqrt(2 v_k / π)` (each bin's
sum is a sum of independent Bernoulli outcomes, one a position; the normal law for its absolute value). Gate R8c holds
`N̄_X` to `E0` within Goldstein's bound. A bin with no pair at a position adds nothing there (`q_k = 0`). A `v_k`
below zero (f64 rounding can leave a `q_k` a few units of `1.1e-16` above one) is taken as zero. A bin with `v_k = 0`
adds nothing to `E0` or to Goldstein's sum: every `q_k` of it is 0 or 1, so its sum `Σ_pos (q_k − Y_k)` is 0 in every
draw, and it adds exactly nothing to `N̄_X` either.

**The quantity staked: the miscount above its own floor**, `K_X = ECE_X − N̄_X`. A calibrated model has
`E[K_X] = 0` whatever its sharpness (section 0); a raw `ECE` would carry the difference of the two arms' floors,
which differ in every seed because the arms differ in bits.

**CAL.** `d_s = K_b(s) − K_a(s)`. CAL-VOID when a gate it serves is red (C1, C2, C3, C4, C5, C6, R7f, R8a, R8b, R8c, R8d, R8e, G-RULE, S1) or fewer
than five seed pairs pass. Otherwise CAL-A-BETTER when `t > 2`: arm (a) is calibrated better than arm (b). CAL-A-WORSE
when `t < −2`. CAL-LEVEL otherwise.

**Printed beside it.** Raw `ECE` and its paired `t`; `E0` for every model; the top-choice form (at each position the
byte of largest `P`, the lowest byte on a tie; fifteen equal-width bins; `ECE_top = Σ_k (n_k / 51,200) |mean P_k −
share correct_k|`, Guo and co-authors' form); the reliability tables of both forms for every model.

**CALNULL.** `k` = the count of the ten trained models whose `ECE` is over its own null's 95th percentile.
CALNULL-VOID when a gate it serves is red (C1, C2, C3, C4, C5, C6, R7f, R8a, R8b, R8c, R8d, R8e,
G-RULE, S1, the same gates as CAL), when fewer than ten trained models pass, or when an `ECE` or a 95th percentile
is not finite. Otherwise CALNULL-ALL-OVER when `k = 10`, CALNULL-ALL-UNDER when `k = 0`, CALNULL-SPLIT when
`1 ≤ k ≤ 9`. If every model were calibrated, each would land under its 95th percentile with chance 0.95, and all ten
with chance `0.95^10 = 0.60`: CALNULL-ALL-UNDER is then the likeliest answer, not a certainty, and the results say so.

## 4. The three relational rows

| | answer | by what proof or measurement |
|---|---|---|
| one thing or the set | The set. Every rule reads five seeds of each arm, paired, and its answer is about the arm. Within a model, each quantity is over a stated set: the letters of first and second mentions in 664 or so (name, bin) cells of 15,503 windows (FAR), 24,000 + 24,000 windows (MEM), the ten pairs of an arm's seeds against its starts' ten (AGREE), every feed-forward set (CHANNEL), all 13,107,200 pairs (CAL). No answer is read from one model, one window or one set | by construction of the quantities in section 3 |
| which reader, kept or fresh | Rows 5, 6 and 8: the model's own read-out (its log-probabilities), kept; no reader is fitted. Each window is read from an empty context, a fresh context a window, so row 5's earlier mention lies at most 127 bytes back. Row 7, AGREE: a fixed formula (linear CKA) on the vector the model's own read-out reads, the stage-15 stream after `ln_f` with its learned weight, centred within each position; it fits nothing, and it is not itself a reader of the model's. CHANNEL: a fixed formula on the weights; no state is read | by construction; no fit appears in section 3; gate R7f holds the instrument's read-out of that vector to the exporter's log-probabilities |
| the joint measured or not | Not measured, and not claimed. Each rule reads one quantity. No rule and no sentence of the results joins rows 5 to 8, or joins them to the claim's clauses (rows 1 to 4, BEATQ-2) | stated in section 9, "what is not claimed"; the results' independent reader checks it |

## 5. Labels

- Every answer FAR, MEM, AGREE, CHANNEL, CAL and CALNULL, whichever comes true, is **measured**, on this domain: F2's
  arms (a) and (b), seeds 1 to 5, 1,500 steps of ORIGIN-1's recipe on TinyStories-valid, trained by holon-reason-train
  at the commit the exporter's manifest names, on this session's machine (4-core x86-64, f32); read on the scoring text
  (bytes 80,000,000 to 81,999,999 of TinyStories-train) and, for MEM, on windows of TinyStories-valid; at the windows
  and stage section 3 names. A LEVEL answer is measured too: it says the mean difference lies within twice its
  standard error at five seeds, and does not say the arms are alike.
- A `-VOID` answer is measured as a fact about the run (which gate, which number) and says nothing about the arms.
- The CKA invariance to an orthogonal map, the zero of one-bin calibration error, the equal expectations of a
  calibrated model's `ECE` and its null's, and the propriety of the log score are **proved** (section 0) and are
  gated, not measured. Goldstein's bound and Higham's rounding bounds are **proved** results cited.
- The simulated rates (the power table, the jackknife's 0.032 to 0.115 and 0.063 to 0.066, AGREE's power) are
  **measured** on named made noise models (five normal seeds; `μ + u_i + u_j + e_ij` with the stated spreads), not on
  any model's states.
- The approximations `p/(n+p)` for CKA's isotropic floor and `E0` for the calibration null are **wagers** about the
  real states until gates R7b and R8c read them; the rounding tolerance of gate R7f is a **wager** that the exporter's
  read-out performs the f32 operations its bound counts.
- ORIGIN-1's values stay measured on their own domain and VOID as frozen; this plan neither raises nor corrects them.
- What the descriptions print (section 3, "printed beside") is measured and carries no answer word.

## 6. Gates and their plants

Every gate runs on the exploring pair (seed 9) and on made inputs before any read of seeds 1 to 5 (before the staked
run, AGREE's C4 runs on R7g's made sets, since the pair has one seed an arm and `G` needs pairs of seeds), and again in the
staked run where it reads the staked files (C1 to C5, R6a, R7d, R7e, R7f, R8c, S1). A plant is caught when its gate is
red. A gate that does not convict its plant is a missing test, and the run does not start. Every made input has a
stated seed: R5b `default_rng(20261224 + 51)`; R7a `+ 71`; R7b `+ 72`; R7c `+ 73`; R7g `+ 74`; R8a and R8b `+ 81`.
Every array is cast to f64 before any arithmetic, in both instruments.

**The carried-difference plants (gates R5d, R6c, R7g, R7h, R8d) and M-PLANT-OBS.** Each builds five made seed pairs
from the exploring pair's real files, puts a difference of known sign one state below what the rule reads, pushes it
through the rest of the instrument (the read-out of gate R7f, CKA, the channel formula, the null), and requires the
rule to return A-MORE, its mirror (the planted slot swapped) A-LESS, and the empty plant (both slots the same files)
LEVEL. Plant sizes vary over the five made seeds as `1 + 0.25 e_s`,
`e = (−1, −0.5, 0, 0.5, 1)`, so the standard error is not zero.

| gate | serves | numeric criterion | the planted fault it must catch, by an error in what it breaks |
|---|---|---|---|
| C1 files | all | every file's sha256 equals the manifest's; each manifest's arm and seed equal its directory's; its weights sha256 equals that of the canonical weights file `<arm>.s<seed>.1500.bin` (or the start file); the weights file's tensor count is its arm's (25 or 64); the 20 weights sha256 of seeds 1 to 5 (ten trained, ten starts) are distinct; its text sha256 is the scoring text's (325732e6…d10d7144) or TinyStories-valid's (94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4); for every window, `win.u8` equals the text's bytes at its start, and `starts.u64` equals the starts recomputed (`score400` by NumPy, stride by formula, T by the port of gate R6a, H from the list) | one byte of a `logp.f32` flipped; one window of `win.u8` shifted by one byte; a seed-2 manifest beside seed-1 files; arm (a)'s stride export placed in arm (b)'s directory |
| C2 rows sum to one | all | for every row of every full `logp.f32` and `logp64.f32`, `|Σ_v exp(logp) − 1| ≤ 2.0e-5`. Derived: the f32 sum of 256 terms inside the log-softmax is off by at most 255 u relative (u = 2⁻²⁴), which shifts every logp alike; rounding of each logp adds at most 40 u (entries under e⁻⁴⁰ add nothing); `295 u = 1.76e-5` | one window's logp multiplied by 1.001 (the row sum moves by about 0.001 times the row's entropy); logits written in place of logp |
| C3 bits match the trainer | all | on every trained model (seeds 1 to 5 and the exploring pair, each with the trainer's printed score line kept: section 9), the instrument's bits a character on `score400` equals the trainer's printed four-decimal score within `5.2e-5` (half a unit of the fourth decimal, plus `2e-6` for f32 rounding of each target logp summed in f64); and on every model, the starts included, the target-only file equals the full file's target column bit for bit. No trainer prints a score for a start, so a start's first half is not read here: a start's files are tied by C1 (its weights sha256 equals the start file's, its windows equal the text), C6 (the drawn-again start equals the trainer's own step-0 file, seed 9) and R7f (its stage 15 read out gives its logp) | the row read as the distribution over byte p instead of p + 1 (off by one position) |
| C3b the target-only rules sit on their windows | FAR, MEM | for each of the stride, T and H rules of every model: the target-only file's first 64 windows equal `logp64.f32`'s target column bit for bit; and on those 64 windows, over rows 0 to 126 for all three offsets, the mean bits read against `win[p + 1 + o]` for `o` in −1, 0, +1 is smallest at `o = 0` (a model predicts the byte after its row, not its neighbours) | a made copy of the exploring (a) stride export with each window's logp rows moved one row on (row p written at p + 1): the smallest mean moves off `o = 0` |
| C4 identity floor (M-FLOOR-UNSTAKED) | FAR, MEM, AGREE, CHANNEL, CAL, CALNULL | each paired rule run with arm (a)'s files as both arms gives `|d_s| ≤ 1e-12` for every seed (for AGREE, `|G| ≤ 1e-12` and every `|G_(i)| ≤ 1e-12`); CALNULL through CAL's floor and null, which it shares | one plant a rule, each an error in one slot: FAR, in the (b) slot each first- or second-mention letter at index j is read at index j + 1: its bits and the bin of j + 1, keeping its own label and name (a mention's letters lie at indices 1 to 127, so j + 1 lies inside the window and no letter is dropped); MEM, the (b) slot's T read at draws 1 to 23,999, draw 0 left out (a set of 23,999 windows, so its mean moves); AGREE, the (b) slot's starts read at stage 11; CHANNEL, the (b) slot skipping its last feed-forward set; CAL, the (b) slot's null drawn with the seed formula of the other arm |
| C5 the models learned | all | every trained model reads below 3.0 bits a character on `score400` (ORIGIN-1's G2; the byte-pair table counted on TinyStories-valid reads 3.311 on the whole scoring text, section 0) | a start's files offered as a trained model's (it reads near 8 bits) |
| C6 the starts are the trainer's | all (AGREE and CHANNEL read the starts; every rule through C1, which ties each start file to it) | the start of seed 9 drawn again from the "init" stream, for each arm, has the same sha256 as the trainer's own step-0 HRT1 file for that seed and arm | a start drawn from the "windows" key in place of "init" |
| R5a classes partition | FAR | the three classes, each formed from its own definition, are disjoint and their counts sum to N × 128 | "other" defined as "not a letter" (letters after punctuation fall in no class; the sum falls short) |
| R5b mention finder | FAR | on a made text of 40 windows with planted names (first and second mentions, a name cut at the window's end, a name at index 0, a partial earlier occurrence), the counts of first and second mentions and their letters equal the planted counts exactly | a finder that counts a token ending at index 128 (cut at the window's end) as whole |
| R5c matching | FAR | two made target files (f32) on the stride windows' real mentions. First: every first-mention letter costs `1 + k` bits and every second-mention letter `k` bits, `k` its bin, whatever the name: `|F − 1| ≤ 1e-6`. Second: every mention letter costs 1 bit for the four commonest names and 4 bits for every other, first or second alike: `|F| ≤ 1e-6`. Derived: f32 rounding of a log-probability up to `8 ln 2` nats is at most `2⁻²⁴ × 5.55 = 3.3e-7` nats (`4.8e-7` bits), and `F` is a weighted difference of two means, so `9.5e-7` | the instrument without the bin matching (on the first file it reads `F ≠ 1`, since the two kinds of mention sit at different indices); the instrument without the name matching, draft 1's form (on the second file it reads −0.0376, section 0) |
| R5d carried plant | FAR | on the exploring (a)'s first 2,000 stride windows (stage 15 exported for them), the (a) slot's stage-15 rows that predict second-mention letters are moved by `α_s ‖h‖ g / ‖g‖`, `g` the gradient of the target's log-probability with respect to the stage-15 row through `ln_f` and the tied table (in f64), `α_s = 0.05 (1 + 0.25 e_s)`, and the log-probabilities formed again by gate R7f's read-out; the (b) slot is the unplanted files on the same 2,000 windows. The rule returns FAR-A-MORE; the slots swapped, FAR-A-LESS; both slots unplanted, FAR-LEVEL | the rule's two slots read in reverse order (the plant reads FAR-A-LESS) |
| R6a the drawn windows | MEM | the instrument's port of SplitMix64, `stream_seed` and `below` (CIRISHolon rng.rs) gives the exporter's starts for every T window of the seed; each seed's H list file, as written by `python3 experiments/kindscope/beatq1.py --hlists`, equals the list recomputed from those draws by section 3.2's H rule, element for element; and every H start lies at least 129 bytes from every one of that seed's 24,000 drawn starts | H built against seed 2's draws for seed 1 (overlaps are found) |
| R6b planted memoriser | MEM | on a copy of the exploring arm (a)'s T file with each target probability replaced by `(1 − w) P + w` (w = 0.05), the instrument's `M` rises by the bits the made file itself loses on T, within 1e-9 | T and H swapped in the instrument (it reads the rise with the wrong sign) |
| R6c carried plant | MEM | on the exploring (a)'s first 500 T and first 500 H windows (stage 15 exported for them), the (a) slot's stage-15 rows of T windows are moved as in R5d at every position, and the log-probabilities formed again by R7f's read-out; `M` is formed on those 500 + 500 windows; the (b) slot is the unplanted files. The rule returns MEM-A-MORE; swapped, MEM-A-LESS; both unplanted, MEM-LEVEL | `M` formed as `b(T) − b(H)` (the plant reads MEM-A-LESS) |
| R7a CKA identity | AGREE | for X the exploring arm (a)'s staked state set, `CKA(X, X)` and `CKA(X, 3 X Q + 1 mᵀ)` (Q a seeded random orthogonal 192 × 192, m a seeded constant row) equal 1 within 1e-9 | CKA without column centring (the shifted copy reads under 1) |
| R7b CKA floor | AGREE | 20 pairs of independent seeded normal sets of 800 × 192: mean CKA within 0.01 of `p/(n + p) = 0.1935` | the numerator not squared (`||AᵀB||_F` in place of its square) |
| R7f the read-out | AGREE; FAR, MEM, CAL and CALNULL (the read-out of their carried plants R5d, R6c, R8d) | on the `score400` files of every model, the starts included, the instrument's own read-out (`ln_f` and the tied byte table, in f64) on stage 15 gives the exporter's logp in every row within the row's own f32 bound, `2 (γ_192 + γ_400 + γ_256) max_v Σ_i |wte_{v,i}| |o_i|`, `o` the row after `ln_f`, `γ_n = n u / (1 − n u)`, u = 2⁻²⁴ (Higham chapter 3: a dot product of 192 terms; the norm's mean, variance, root and division over 192 numbers counted as 400 operations; the log-sum-exp over 256) | stage 14 offered as stage 15 |
| R7g carried plant | AGREE | made sets from the exploring (a)'s stage 15: each made trained model of slot X is the trained set plus `σ_{X,s}` times seeded normal noise (in units of the set's root-mean-square entry), `σ_{a,s} = 0.5 (1 + 0.25 e_s)`, `σ_{b,s} = 1.5 (1 + 0.25 e_s)`; each made start of both slots is the exploring (a) start's set plus noise of `σ = 1.0`, with the same draws in both slots; all through the staked state set and CKA. The rule returns AGREE-A-MORE; swapped, AGREE-A-LESS; both slots with the same `σ` and draws, AGREE-LEVEL | the rule's two slots read in reverse order (the plant reads AGREE-A-LESS) |
| R7c channel null and plant | CHANNEL | on each arm's seed-9 start: the null of 200 draws (a random feed-forward set, every element of fc and of proj permuted) has the 95th percentile of `|channel|` below 0.1 (ORIGIN-1's G3); the plant (76 units, fc rows × 3 and proj columns × 3, in every set) reads at least 0.3 (on paper 0.985: section 10) | out-share taken from fc in place of proj (the null reads 1) |
| R7d starts near zero | CHANNEL | the mean channel over the ten starts is within ±0.1 of zero (ORIGIN-1's G4) | R7c's planted-channel weights (reading about 0.985 by construction) offered as the starts |
| R7e tensor map | CHANNEL | each HRT1 file's tensor count and lengths equal beat.rs `tensors` for its arm: (a) 25 tensors, 1,100,035 numbers; (b) 64 tensors, 3,201,024 numbers; and the sets read as feed-forward have lengths 147,456 and 147,456 | a reader whose set index is off by one (it reads an attention table as fc; the length check fails) |
| R7h carried plant | CHANNEL | the (a) slot is the exploring (a)'s trained weights with a planted channel in each of its feed-forward sets (`round(76 (1 + 0.25 e_s))` units, fc rows × 5 and proj columns × 5); the (b) slot is the same exploring (a)'s trained weights unplanted, as R5d, R6c and R8d use the unplanted (a) files, so the plant does not rest on the other arm's unread channel level. The rule returns CHANNEL-A-MORE; the slots swapped, CHANNEL-A-LESS; both slots unplanted, CHANNEL-LEVEL | the rule's two slots read in reverse order (the plant reads CHANNEL-A-LESS) |
| R8a calibrated made model | CAL, CALNULL | 20 made sets, each the exploring arm (a)'s `score400` probabilities with outcomes drawn from them (seeded): at least 15 of 20 read under their null's 95th percentile (if the instrument is right, fewer than 15 has chance 0.0003 by the binomial law) | the outcome read at `win[p]` instead of `win[p + 1]` |
| R8b planted temperature | CAL, CALNULL | the same made outcomes with the probabilities at temperature 1.5 (logp / 1.5, normalised again): all 20 read over their null's 95th percentile | an ECE over one bin (it reads zero for every model: section 0) |
| R8c null expectation | CAL, CALNULL | on every trained model, `|N̄_X − E0| ≤ 4 s / √200 + (1/51,200) Σ_k (Σ_pos E|X − q_k|³) / v_k`, `s` the null draws' standard deviation, `E|X − q|³ = q (1 − q) (q² + (1 − q)²)` for a position's Bernoulli outcome; a `v_k` below zero is taken as zero and a bin with `v_k = 0` adds nothing to `E0` or to the sum (section 3.5). Derived: four standard errors of a mean of 200 draws (false red about 6e-5 under the normal law) plus Goldstein's bound for each bin | the null drawn from the uniform law over 256 bytes in place of the model's |
| R8d carried plant | CAL, CALNULL | on the exploring (a)'s `score400` stage 15, the (a) slot's `ln_f` weight and bias are multiplied by `κ_s` (logits times `κ_s`, a temperature of `1/κ_s`), the log-probabilities formed by R7f's read-out and the slot's null drawn from them; the (b) slot is the unplanted (a) files through the same read-out. It is planted in both directions: `κ_s = 4 (1 + 0.1 e_s)` (far over-sure) and `κ_s = (1/4) (1 + 0.1 e_s)` (far under-sure), so the plant does not rest on where the exploring model's own calibrating temperature lies unless it lies outside 1/4 to 4. Each direction returns CAL-A-WORSE; swapped, CAL-A-BETTER; both unplanted, CAL-LEVEL | `K` formed without the floor, raw `ECE`, and the sign of `d_s` flipped together (the plant reads CAL-A-BETTER) |
| R8e the draw on a short row | CAL, CALNULL | on a made copy of the exploring (a)'s `score400` logp with every row shifted by the f32 value of `ln(1 − 2.0e-5)` (each row's f64 sum then about `1 − 2.0e-5`, C2's edge: the row's own sum, within C2's `2.0e-5` of one, times `1 − 2.0e-5`, with the f32 rounding of each shifted entry) and every `u` set to `1 − 1e-6`. The plant needs only that a shifted row's f64 sum is under `u = 1 − 1e-6`; that holds for every row whose own f64 sum is under `(1 − 1e-6) / (1 − 2.0e-5) − 2.4e-6 = 1 + 1.66e-5` (the last term C2's `40 u` for the rounding of the shifted entries), so for every row C2 passes with a margin of `3.4e-6` or more. The gate prints the count of shifted rows whose f64 sum is under `u` and is red if that count is zero. On the made copy each instrument's draw returns a byte at every position, it is the byte section 3.5's rule gives on the normalised row, and the two instruments' 51,200 bytes are equal | the draw taken on the unnormalised row (no byte's cumulative reaches `u`; the draw returns no byte, or the two instruments settle it apart) |
| G-RULE the rule step | all | every plant of section 10 (P-FAR-UP, P-FAR-DOWN, P-FAR-ZERO, P-MEM-UP, P-MEM-DOWN, P-AGREE-UP, P-AGREE-DOWN, P-CHANNEL-UP, P-CHANNEL-DOWN, P-CAL-UP, P-CAL-DOWN, P-CAL-FLOOR, P-CALNULL-TEMP, P-CALNULL-UNDER, P-CALNULL-SPLIT, P-CALNULL-EQUAL, P-CALNULL-BETWEEN), entered as per-model values, run through the instrument's own pairing, sign, `t` and answer code, returns the answer it must; a set with one gate red returns the `-VOID` word; and a set with one per-model value NaN, and a set with one an infinity, each return the `-VOID` word for every rule that reads it ; and for each of FAR, MEM, CHANNEL and CAL, five `d_s` all equal to 0 return the LEVEL word and five `d_s` all equal to one positive number (0.02) return the A-MORE word (CAL-A-BETTER for CAL), each with `SE = 0`; for AGREE, every pair of each of the four sets at one value with `A = A0 = B = B0 = 0.50` returns AGREE-LEVEL, and (a)'s trained pairs all 0.80, (a)'s starts 0.50, (b)'s trained 0.70, (b)'s starts 0.50 (`G = 0.10`, every `G_(i) = 0.10`, `SE = 0`) returns AGREE-A-MORE; and for CALNULL, three made sets of ten trained models' (`ECE`, 95th percentile, `N̄`) in f64, every model with `N̄ = 0.0100` and 95th percentile `0.0110`: P-CALNULL-UNDER, every `ECE` 0.0090, returns CALNULL-ALL-UNDER; P-CALNULL-SPLIT, five `ECE` 0.0120 and five 0.0090, returns CALNULL-SPLIT; P-CALNULL-EQUAL, every `ECE` equal to its 95th percentile (the same f64 value; equal is not over), returns CALNULL-ALL-UNDER; and P-CALNULL-BETWEEN, every `ECE` 0.0105 (between `N̄` and the 95th percentile), returns CALNULL-ALL-UNDER | CAL's `d_s` taken as `K_a − K_b` (P-CAL-UP reads CAL-A-WORSE); `t` formed as `m / SE` (for AGREE `G / SE`) without the `SE = 0` branch (the zero sets then read the `-VOID` word); CALNULL's count taken against `N̄` in place of the 95th percentile (P-CALNULL-BETWEEN and P-CALNULL-EQUAL then read CALNULL-ALL-OVER); CALNULL's count always ten (P-CALNULL-UNDER, P-CALNULL-SPLIT, P-CALNULL-EQUAL and P-CALNULL-BETWEEN then read CALNULL-ALL-OVER) |
| S1 two instruments | all | the second instrument (section 7) agrees on every per-model number: bits, class means, `F`, `M`, CKA, channel, `ECE`, `N̄` and `E0` within 1e-8 absolute (f64 sums over the same f32 inputs differ by order of summation, at most about `10⁷ × 1.1e-16 × the sum`), the null's 95th percentile within 1e-6, and every class, cell and mention count exactly | the second instrument fed the exploring pair's files for one model (the counts agree and the bits do not) |

Reads of seeds 1 to 5 are counted (G-SECOND-READ): the instrument appends one line to
`experiments/kindscope/beatq1_reads.jsonl` for each file it opens, and the results print the count. The staked run
opens each file once; the second instrument opens each once more for S1, to compute the same numbers, not to retest.

## 7. The second instrument

A separate author, started outside the repository, builds `experiments/kindscope/beatq1_b.py` from the sheet
`experiments/kindscope/beatq1_sheet.md`. The sheet holds no value and does not state any rule under test: no bar, no
answer word, no `t`, no expected value. It holds:

- **Arithmetic.** Every array is cast to f64 before any arithmetic.
- **File formats.** `manifest.json` fields; `win.u8` (N × 129 u8); `starts.u64`; full `logp.f32` and `logp64.f32` (N
  × 128 × 256 f32 LE, row p over byte p + 1); target-only form (N × 128 f32 LE); `stage_SS.f32` (N × 128 × 192 f32 LE);
  HRT1 ("HRT1", u32 count, then u32 length and f32s for each tensor) with the tensor order and names of beat.rs
  `tensors`; the window rules `score400` (the starts
  `numpy.random.default_rng(20261208).choice(len − 128 − 2, 400, replace=False)`, `len` the scoring text's length),
  `stride:START:STRIDE:COUNT`, `train:SEED:FIRST:COUNT`, and a list of starts.
- **Quantities, as formulas.** Bits of a prediction; the three classes; the name rule and the list it gives; tokens,
  whole tokens, first and second mentions; the (name, bin) cells and `F` with the cell rule, and the bin-only form;
  the window-mean bits of a set; the H-candidate rule and its permutation seed; `M` and the shift; `ln_f` as beat.rs
  computes it; linear CKA; the 800 × 192 state set (positions 63 and 127, after `ln_f`, centred within each position)
  and ORIGIN-1's form; the channel of a feed-forward set and the sets of each arm; `ECE` over all outcomes with twenty
  bins; `ECE_top` with fifteen; the normalisation of each row by its own f64 sum before any of these; the null's draw rule (the first byte whose cumulative normalised probability, summed in byte order, is at least `u`, else the highest byte with nonzero probability) and seeds; `N̄`, `E0` and `K`, with `E0`'s sum over bins taken as section 3.5 states it (a `v_k` below zero taken as zero; a bin with `v_k = 0` adds nothing to `E0` or to the sum of third moments over `v_k`).
- **Parameters.** The seeds 1 to 5 and 9; the window rules; stage 15 and stage 11; 200 draws; the seeds 20261224 and
  `20261224 + 1000 × arm + seed`, with `arm` (0 for (a), 1 for (b)) and `seed` the model's own from its export's
  manifest.json, never the slot it is read in; the bin edges.
- **Output names.** One JSON file, keyed `<arm>.s<seed>` and `<arm>.s<seed>.start`, with the fields `bits_score400`,
  `class_bits.{inside,start,other,first,second}`, `class_counts`, `cell_counts`, `F`, `F_binonly`, `F_unmatched`,
  `bits_T`, `bits_H`, `bits_S`, `M`, `M_nooverlap`, `stage15_cka.<other model>`, `stage15_cka_origin.<other model>`,
  `stage11_cka.<other model>`, `channel.set<k>`, `channel_mean`, `ece_all`, `ece_top`, `null_mean`, `null_p95`, `E0`,
  `K`.

The rules (section 3), the pairing, `t` and the answers are formed by the first instrument alone from these numbers,
once S1 holds; gate G-RULE checks that step.

## 8. Lessons that apply

| misfit | what it says | what in this plan stops it |
|---|---|---|
| M-PLANT-OBS | plant on this carrier before reporting absence | gates R5d, R6c, R7g, R7h, R8d plant a carried difference one state below each paired rule's read, on the exploring pair's real files, and the rule must return A-MORE and A-LESS on it; a LEVEL answer is read only with those green. The other gates are unit tests of a step: R5c and R5b on made files, R6b and R8b on made outputs, R7a on an identity, R7c on a start |
| H-PLANT-BY-CONSTRUCTION | a plant put where the rule reads it recovers itself and shows nothing of the pipeline | the carried plants above are put one state below the read and pass through the read-out, CKA, the channel formula or the null; section 10's plants are rule-step checks (G-RULE) and are named so |
| M-ONE-MODEL-DELTA | beating one baseline earns "beats that baseline" | section 2: every answer is "(a) beyond arm (b)"; no answer is read as "the beat improves quality"; no answer is laid to sharing, the turn or the count of numbers alone |
| H-POWER | a null at the real sample size must return the other outcome | sections 2, 3.0 and 3.3: the bar in the run's own `sd`, the power simulated for the paired `t` and for AGREE's jackknife; the carried plants and G-RULE show each rule returning each answer at n = 5; MEM prints its window-sampling resolution |
| M-BASE-RATE-OMITTED | an accuracy carries its base rate and a permutation null | FAR prints class counts, shares, the byte-pair floor and a label-shuffle null; CAL stakes each model above its own sampling floor; every paired `t` carries its exact sign-flip p (AGREE its permutation p) |
| M-TAG-AS-PROPERTY | a probe carries a random-label control | FAR's label-shuffle null of first and second mentions within a name |
| M-FLOOR-UNSTAKED | every difference has an identity floor on the same instrument | gate C4, with a plant for each paired rule |
| KS-NULL-EXPECTATION | a null's expected value is derived before it is staked | AGREE's null is the starts' agreement, staked inside `G`; CKA's isotropic floor `p/(n+p)` checks the formula (R7b); `E0` for the calibration null (R8c); the jackknife's rate simulated (3.3) |
| KS-ONE-WORD-PAIR | a pooled effect can be one pair counted many times | FAR matches within a name and prints the distinct names, the name-weighted `F` and `F` without Lily |
| G-SECOND-READ | a test set read twice is not a test | seeds 1 to 5 opened once by the staked run; reads counted in a log; no instrument of this side prints on the exploring pair before the freeze; the totals and bits by place CIRISHolon's side printed on it are listed in section 0 and on the ledger |
| M-DEVICE-CLASS | the device class is part of the artifact | the results record the machine, the dtype (f32 files, f64 arithmetic) and the exporter's commit |
| KS-EXACT-ZERO-ACROSS-BATCH | an exact-zero bar across batch layouts reads summation noise | C4's floor is 1e-12, not 0, and S1's, R5c's, R7f's and R8c's tolerances are derived from rounding and sampling |
| KS-DIRECT-ONLY, KS-PRICE-NOT-COST, G-REBUILT-AFTER-REMOVAL | causal claims need the full network and a realised intervention | this plan makes no causal claim and removes nothing; row 2's removal is BEATQ-2's |
| M-LONE-READ-FOR-A-JOINT, M-READER-LEFT-OUT, M-JOINT-NOT-MEASURED (CIRISHolon conformance/gravity/MISFITS.md lines 96 to 98) | one chart at one stage, a fresh fit, a joint unmeasured | section 4: the set, the model's own read-out and the vector it reads, no joint claimed |

## 9. What would stop the run, and what goes back to the research lead

**What stops the run.** A red gate stops the rules it serves (section 6) and they read `-VOID`; the gate's failure is
not mended by an edit, only by an amendment committed alone before any rerun, saying what had been seen. Fewer than
five seed pairs with passing files stops every rule. A result that is not one of the answers written here goes to the
lead before anything is written.

**Each run's cost** (the exporter at 0.10 s a window, section 0; restated from one timed export of the exploring pair
before the staked run; the instrument reads in minutes):

| run | windows a model | models | each run | all of them |
|---|---|---|---|---|
| `score400`, full logp, target-only, stages 11 and 15 | 400 | 10 trained, 10 starts, 4 exploring | 40 s | 16 min |
| `stride:0:129:15503`, target-only, full logp of the first 64; stage 15 of the first 2,000 for exploring (a) | 15,503 | 10 trained, 2 exploring | 26 min | 310 min |
| T, `train:SEED:0:24000`, target-only, full logp of the first 64; stage 15 of the first 500 for exploring (a) | 24,000 | 10 trained, 2 exploring | 40 min | 480 min |
| H, the list of 24,000 starts, the same files | 24,000 | 10 trained, 2 exploring | 40 min | 480 min |
| the instrument (both instruments, every rule, the nulls, the carried plants) | | | under 20 min | under 40 min |

No single run is over an hour. The exports are 60 runs (24 + 12 + 12 + 12), 771,636 windows, about 21 hours of one
core at 0.10 s a window, and about 4.1 GB on disk (full logp of `score400` 52 MB a model; two stages 79 MB a model; a
target-only file 8 to 12 MB; a 64-window full file 8 MB; the exploring stage-15 files 197 MB and twice 49 MB).

**What is kept in the repository** (`PROCESS.md`, section 4: keep the files a report's numbers come from), under
`experiments/kindscope/beatq1_data/`: every `manifest.json` (each file's sha256, the exporter's command and the
holon-reason-train commit), every `starts.u64`, the per-model JSON of both instruments, the gates' printed numbers,
and `experiments/kindscope/beatq1_reads.jsonl`. The exports themselves (4.1 GB) stay outside, named by their sha256;
`experiments/kindscope/beatq1_exports.sh` holds the 60 exporter commands, one a line, and is the first half of
`rerun:`. Its first line, before the exporter commands, is `python3 experiments/kindscope/beatq1.py --hlists --seeds
1,2,3,4,5,9 --out /home/user/runs/beatq1/hlists`, which writes each seed's H list by section 3.2's rule (gate R6a
requires each list equal to the one it recomputes). The second half of `rerun:`, `experiments/kindscope/beatq1.py`, runs
`experiments/kindscope/beatq1_b.py` on the same exports for gate S1 and reads its JSON.

**For the research lead.**
1. The task line names "issue #45, rows 5 to 8": no RT task in `study/questions.json` names F2 or issue 45. Whether
   these questions go in that file is yours.
2. Five seeds with twice the standard error leave LEVEL by luck with chance 0.116 a rule and 0.46 for at least one of
   five. The plan keeps CIRISHolon's bar and prints the family figures and the sign-flip p (no lower than 0.0625 at
   five seeds). A stricter bar (for example `t` beyond 2.78, 0.05 two-sided at 4 degrees) or more seeds is your call.
3. AGREE departs from the issue's words and from ORIGIN-1's form in three ways: it stakes the gain made by training,
   `(A − A0) − (B − B0)`, where the issue's words read as the raw `A − B`; it reads the stream after `ln_f`, the vector
   the read-out reads, where ORIGIN-1 read the stream before it; and it centres within each position, where ORIGIN-1
   centred over both. ORIGIN-1's form and the raw `A − B` are printed. Which is staked is yours to rule before the
   freeze.
4. CHANNEL stakes the w-channel's level in each arm, seed by seed; the issue asks for it "between seeds". The
   w-channel has no between-model form that is ORIGIN-1's, so CHANNEL is not a reading of whether the seeds share one
   structure; its between-seed spread and sorted-profile agreement are printed. Whether to keep CHANNEL as it reads,
   stake a between-seed quantity in its place, or drop row 7's channel half is yours to rule before the freeze.
5. CAL stakes calibration over every outcome less its sampling floor (`ECE − N̄`) and prints the raw and top-choice
   forms. The opposite choice is yours to make before the freeze.
6. The exports total about 21 core-hours over 60 runs, none over an hour. Whether to queue them beside the training
   runs is yours.
7. ORIGIN-1's results prose says G1 fired on 7 of 12 models; its file says 9 of 12 (READ section 1). A correction is a
   new record, and it is yours.
8. The milestone ruling and issue 45's row 4 (section 1) bear on BEATQ-2, not on this plan; the ruling is yours.
9. READ.md, which this plan stands on, was committed on claude/beat-quality-45 (blob 1ba566b4…). It is now on this
   plan's branch, the same blob, in its own commit made before mend 2, with the counting script of section 0
   (`study/forward/beat.quality/beatq1_textcount.py`). Nothing is owed here before the freeze.

**What the plan needs from CIRISHolon's side** (exporter options the context file does not list): a target-only
log-probability file; a rule from a list of starts in a file; the start offset of every window written with every rule
(`starts.u64`); the full logp of a rule's first 64 windows beside its target-only file; stage 15 for a rule's first K
windows; every file's sha256 in `manifest.json`, with the exporter's command and the holon-reason-train commit, and a `seed` member beside `arm` (C1 and section 3.5 read it; the exporter as built writes `arm` and no `seed`); an
export from a model's start, drawn again with the seed's "init" stream, with its HRT1 file written; the trainer's own
step-0 HRT1 file for seed 9 of each arm (gate C6); a chosen subset of stages (11 and 15) in place of all sixteen; the
trained weights of seeds 1 to 5 and 9 for both arms, with each run's printed score line kept; and, if the issue's
dictionary control is to be read, D1's T and H exports (section 3.2).

**What is not claimed.**
- That arm (a) reasons better or worse than arm (b). Rows 5 to 8 read output and agreement; the claim's clauses are
  BEATQ-2's.
- Anything beyond arm (b) as the baseline (M-ONE-MODEL-DELTA): arms (c), (d), (e), (f) are not read here.
- That any answer is due to the turn, the sharing of weights or the count of numbers separately; arm (e) is the run
  that separates the first two.
- Anything at another size, recipe, step count, text or machine.
- That a LEVEL answer shows the arms alike.
- That lower bits means better calibration, or the reverse.
- That a name's second mention measures far context in general: it is one kind of far context, at most 127 bytes
  back, on one text.
- That CHANNEL reads whether the seeds share one structure (section 3.4).
- Any reading of ORIGIN-1's values as F2's control in a test: they are printed as the issue's named control, on
  another shape, VOID as frozen.
- Any period, chart, key or law.
- Anything about the fast predictors (CIRISHolon's kernel process, alone or with the model's chart handed over, and
  arm (f)): they are left to BEATQ-3, a plan of their own, and this plan adds no predictor. The goal of 2026-12-24
  points the judging at them; their reads get their rules and their freeze in BEATQ-3, not here.

## 10. The draft's own arithmetic (read by `Audit/prereview_check.py`)

The paired stakes are on `t = m / SE` (AGREE's on the jackknife `t`); their tables give the centre of each
hypothesis, and section 3.0 gives the chance of crossing a bar. The plants below are rule-step plants: made per-model
values entered at the rule step and run by gate G-RULE through the instrument's own rule code. They show the rule
step returning each answer; the carried plants of section 6 show the pipeline doing so. The paired plants are made
five-seed sets: per-seed differences `δ + σ e_s` with `e = (−1, −0.5, 0, 0.5, 1)`, so `sd = 0.7906 σ`,
`SE = 0.35355 σ`, and with `σ = 0.01`, `δ = 0.02` gives `t = 5.657`. For FAR, P-FAR-UP subtracts `δ_s` from the bits
of (a)'s second-mention letters (arm (a) saves more, `d_s = +δ_s`) and P-FAR-DOWN adds it (`d_s = −δ_s`). For MEM,
P-MEM-UP takes `δ_s` from the bits of (a)'s T windows (`d_s = +δ_s`) and P-MEM-DOWN adds it. For CHANNEL and CAL the
made per-model values enter as `d_s`. P-CAL-FLOOR enters per-model values whose floors differ by 0.005 between the
arms in every seed and whose `K` is `0.0005 e_s` in arm (a) and `0.0005 e_(6−s)` in arm (b): `m = 0`, `t = 0`, CAL-LEVEL,
while raw `ECE` would read `t` far beyond 2. AGREE's plant: trained (a) pairs `0.80 + 0.01 (e_i + e_j)`, (a)'s starts
0.50, (b)'s trained 0.70, (b)'s starts 0.50: `G = 0.10`, jackknife `SE = 0.00707`, `t = 14.14`. CALNULL's plant: ten
copies of the exploring arm (a) at temperature 1.5. CALNULL's other four plants are made sets of ten (`ECE`, 95th percentile, `N̄`), every model with `N̄ = 0.0100` and 95th percentile 0.0110: P-CALNULL-UNDER, every `ECE` 0.0090 (count 0); P-CALNULL-SPLIT, five at 0.0120 and five at 0.0090 (count 5); P-CALNULL-EQUAL, every `ECE` equal to its 95th percentile (count 0, equal is not over); P-CALNULL-BETWEEN, every `ECE` 0.0105 (count 0 against the 95th percentile, 10 against `N̄`). The channel plant's paper value: 76 of 768 units (share f = 0.099)
scaled by 3 in both shares; the indicator's variance `4 f (1 − f) = 0.357`; a row sum of 192 half-normal values has
relative spread `0.603 / (0.798 √192) = 0.0545`, so the noise's variance is `(1 + 8 f) × 0.0545² = 0.0053`, and the
correlation is `0.357 / (0.357 + 0.0053) = 0.985` (ORIGIN-1 read 0.9853 on v6's start). R5c's second made file on the
scoring text's mentions: the name-blind form reads −0.0376 and the within-name form 0.

```prereview
[
{"kind": "stake", "id": "FAR", "quantity": "t of d_s = F_a(s) - F_b(s), F within name and bin, five seeds",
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
{"kind": "stake", "id": "AGREE", "quantity": "jackknife t of G = (A - A0) - (B - B0), CKA after ln_f, centred within position",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; the jackknife's rate and power are simulated in section 3.3",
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
{"kind": "stake", "id": "CAL", "quantity": "t of d_s = K_b(s) - K_a(s), K = ECE less its null's mean, five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "CAL-A-BETTER", "lo": 2.0}, {"name": "CAL-A-WORSE", "hi": -2.0}],
 "separates": [["no difference", "a better"], ["no difference", "a worse"], ["a better", "a worse"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "a better", "label": "true mean 4 SE", "reads": 4.0, "expect": "CAL-A-BETTER"},
           {"hypothesis": "a worse", "label": "true mean -4 SE", "reads": -4.0, "expect": "CAL-A-WORSE"}]},
{"kind": "plant", "id": "P-CAL-UP", "stake": "CAL", "lands": 5.657, "must": "CAL-A-BETTER"},
{"kind": "plant", "id": "P-CAL-DOWN", "stake": "CAL", "lands": -5.657, "must": "CAL-A-WORSE"},
{"kind": "plant", "id": "P-CAL-FLOOR", "stake": "CAL", "lands": 0.0, "must": {"lo": -1.0, "hi": 1.0}},
{"kind": "stake", "id": "CALNULL", "quantity": "count of the ten trained models over their own null's 95th percentile",
 "margin": 0.4, "margin_reason": "the count is a whole number; an edge half way between two counts is 0.5 from both, and 0.4 is under that",
 "regions": [{"name": "CALNULL-ALL-UNDER", "hi": 0.5}, {"name": "CALNULL-ALL-OVER", "lo": 9.5}],
 "separates": [["calibrated", "miscalibrated"]],
 "table": [{"hypothesis": "calibrated", "label": "every model under its p95", "reads": 0, "expect": "CALNULL-ALL-UNDER"},
           {"hypothesis": "miscalibrated", "label": "every model over its p95", "reads": 10, "expect": "CALNULL-ALL-OVER"},
           {"hypothesis": "mixed", "label": "half over", "reads": 5, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-CALNULL-TEMP", "stake": "CALNULL", "lands": 10, "must": "CALNULL-ALL-OVER"},
{"kind": "plant", "id": "P-CALNULL-UNDER", "stake": "CALNULL", "lands": 0, "must": "CALNULL-ALL-UNDER"},
{"kind": "plant", "id": "P-CALNULL-SPLIT", "stake": "CALNULL", "lands": 5, "must": {"lo": 0.5, "hi": 9.5}},
{"kind": "plant", "id": "P-CALNULL-EQUAL", "stake": "CALNULL", "lands": 0, "must": "CALNULL-ALL-UNDER"},
{"kind": "plant", "id": "P-CALNULL-BETWEEN", "stake": "CALNULL", "lands": 0, "must": "CALNULL-ALL-UNDER"},
{"kind": "stake", "id": "R7c-PLANT", "quantity": "w_channel of a start with the planted channel (gate R7c)",
 "margin": 0.05, "margin_reason": "the spread of a start's channel is about 1/sqrt(768) = 0.036; 0.05 is over it",
 "regions": [{"name": "SEEN", "lo": 0.3}],
 "separates": [["planted", "unplanted"]],
 "table": [{"hypothesis": "planted", "label": "76 units scaled by 3", "reads": 0.985, "expect": "SEEN"},
           {"hypothesis": "unplanted", "label": "a start", "reads": [-0.1, 0.1], "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-R7c", "stake": "R7c-PLANT", "lands": 0.985, "must": "SEEN"},
{"kind": "stake", "id": "R5c-NAMES", "quantity": "F on gate R5c's second made file (cost by name alone)",
 "margin": 5e-7, "margin_reason": "the derived f32 bound on F is 9.5e-7; the green edge sits at 1e-6, at least 5e-7 from both cells",
 "regions": [{"name": "GREEN", "lo": -1e-6, "hi": 1e-6}],
 "separates": [["matched within name", "matched by bin only"]],
 "table": [{"hypothesis": "matched within name", "label": "the staked form", "reads": 0.0, "expect": "GREEN"},
           {"hypothesis": "matched by bin only", "label": "draft 1's form", "reads": -0.0376, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-R5c-BLIND", "stake": "R5c-NAMES", "lands": -0.0376, "must": {"hi": -0.001}},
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
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "R5c-NAMES": ["GREEN", "BETWEEN"]},
 "branches": [{"id": "R5c-RED-GATE", "when": {"gate": ["fail"]}},
              {"id": "R5c-GREEN", "when": {"gate": ["pass"], "R5c-NAMES": ["GREEN"]}},
              {"id": "R5c-CONVICTED", "when": {"gate": ["pass"], "R5c-NAMES": ["BETWEEN"]}}]},
{"kind": "numbers", "cited": [
 {"value": "0.8933", "find": "0.89327", "source": "experiments/kindscope/origin_result.json"},
 {"value": "0.7137", "find": "0.71368", "source": "experiments/kindscope/origin_raw.json"},
 {"value": "0.7618", "find": "0.76177", "source": "experiments/kindscope/origin_raw.json"},
 {"value": "0.9853", "find": "0.98533", "source": "experiments/kindscope/origin_result.json"},
 {"value": "0.0631", "find": "0.06306", "source": "experiments/kindscope/origin_result.json"},
 {"value": "1.6291", "source": "study/forward/beat.quality/issues/RATCHET_45.md"},
 {"value": "1.6760", "source": "study/forward/beat.quality/issues/RATCHET_45.md"},
 {"value": "19,447,282", "source": "experiments/kindscope/PREREG_ORIGIN1.md"},
 {"value": "0.076", "source": "study/forward/beat.quality/reviews/BEATQ1_REVIEW_BARS.md"},
 {"value": "0.1161", "source": "derived: Student's law, 4 degrees, P(|t| > 2) from F(t) = 1/2 + t(t^2+6)/(2(t^2+4)^1.5)"},
 {"value": "2.776", "source": "derived: Student's law, 4 degrees, the 0.975 point"},
 {"value": "0.0625", "source": "derived: 2/32, the smallest two-sided sign-flip p at five pairs"},
 {"value": "0.46", "source": "derived: 1 - (1 - 0.1161)^5"},
 {"value": "0.1935", "source": "derived: p/(n+p) with n = 800, p = 192"},
 {"value": "0.728", "source": "derived: exp(-24000 x 257 / 19446766)"},
 {"value": "1.76e-5", "source": "derived: 295 x 2^-24"},
 {"value": "9.5e-7", "source": "derived: 2 x 2^-24 x 8 ln 2 / ln 2 bits"},
 {"value": "339", "source": "derived: count in the scoring text by section 3.1's name rule, this plan's look at the text"},
 {"value": "3,296", "source": "derived: count in the scoring text on stride:0:129:15503, this plan's look at the text"},
 {"value": "11,942", "source": "derived: first mentions by section 3.1's rule, this plan's look at the text"},
 {"value": "12,468", "source": "derived: second-mention letters in cells holding both kinds, this plan's look at the text"},
 {"value": "0.0376", "source": "derived: name-blind F on R5c's second made file, this plan's look at the text"},
 {"value": "3.311", "source": "derived: byte-pair table counted on TinyStories-valid, bits on the scoring text"},
 {"value": "0.063", "source": "derived: jackknife simulation with one outlying seed, 20,000 draws"},
 {"value": "95 %", "source": "derived: the interval m +- 2.776 SE, Student's law at 4 degrees, 0.025 in each tail"},
 {"value": "52 MB", "source": "derived: 400 x 128 x 256 x 4 bytes = 52,428,800"},
 {"value": "79 MB", "source": "derived: 2 stages x 400 x 128 x 192 x 4 bytes = 78,643,200"},
 {"value": "8 to 12 MB", "source": "derived: 15,503 x 128 x 4 = 7,937,536 and 24,000 x 128 x 4 = 12,288,000 bytes"},
 {"value": "8 MB", "source": "derived: 64 x 128 x 256 x 4 bytes = 8,388,608"},
 {"value": "197 MB", "source": "derived: 2,000 x 128 x 192 x 4 bytes = 196,608,000"},
 {"value": "49 MB", "source": "derived: 500 x 128 x 192 x 4 bytes = 49,152,000"},
 {"value": "4.1 GB", "source": "derived: 24 score400 exports of 131 MB, 12 stride of 16.3 MB, 12 T and 12 H of 20.7 MB, and the exploring stage files 197 + 49 + 49 MB: about 4.14e9 bytes"},
 {"value": "2.0e-5", "source": "derived: gate C2's bound, 295 x 2^-24 = 1.76e-5 rounded up"},
 {"value": "2.4e-6", "source": "derived: 40 x 2^-24 = 2.38e-6, C2's term for the rounding of each logp, rounded up"},
 {"value": "1.66e-5", "source": "derived: (1 - 1e-6) / (1 - 2.0e-5) - 1 - 2.4e-6 = 1.900e-5 - 2.4e-6"},
 {"value": "3.4e-6", "source": "derived: 2.0e-5 - 1.66e-5, R8e's margin inside C2's bound"}]},
{"kind": "new_files", "paths": ["experiments/kindscope/beatq1.py", "experiments/kindscope/beatq1_b.py",
  "experiments/kindscope/beatq1_sheet.md", "experiments/kindscope/beatq1_result.json",
  "experiments/kindscope/beatq1_reads.jsonl", "experiments/kindscope/BEATQ1_RESULTS.md",
  "experiments/kindscope/beatq1_exports.sh", "experiments/kindscope/beatq1_data/"]}
]
```

## Mend 1: every hole and its fix

Reviewers: HOLES (`study/forward/beat.quality/reviews/BEATQ1_REVIEW_HOLES.md`), RELATIONAL
(`study/forward/beat.quality/reviews/BEATQ1_REVIEW_RELATIONAL.md`), BARS
(`study/forward/beat.quality/reviews/BEATQ1_REVIEW_BARS.md`). Every hole is fixed; none is kept as it stood. Where two
reviewers disagree, the row says which was followed and why.

| hole | reviewer | fix | where |
|---|---|---|---|
| FAR matched by bin only compares different names: a name prior, not the earlier mention, can carry `d_s` (blocks) | HOLES 1 | `F` staked within (name, bin) cells weighted by second-mention letters; draft 1's form printed; R5c's second made file (cost by name alone) must read 0 in the staked form, and the name-blind form reads −0.0376 on the text, so R5c convicts it; cell counts (664 cells, 12,468 of 13,331 letters) from the text | 3.1; 0; 6 (R5c); 10 (R5c-NAMES) |
| CAL compares raw `ECE`, whose floor depends on sharpness (blocks) | HOLES 2 | stake `K = ECE − N̄` (the null's simulated mean; a calibrated model has `E[K] = 0`, proved in section 0); raw `ECE` and `E0` printed; P-CAL-FLOOR (floors differ, `K` level) must read CAL-LEVEL in G-RULE; R8d's fault includes the uncorrected form | 0; 3.5; 6 (R8d, G-RULE); 10 |
| CHANNEL reads channel strength, not the same structure across seeds, and the departure is not put to the lead (blocks) | HOLES 3 | the reviewer's option (ii): CHANNEL kept and stated as the level of the w-channel seed by seed; section 1's table and 3.4 say it departs from the issue; between-seed spread and sorted-profile agreement printed; section 9 item 4 asks the lead to keep, replace or drop it before the freeze. Option (i) was not taken: the w-channel has no between-model form that is ORIGIN-1's, so a between-seed quantity would be a new measure the issue does not name, and that choice is the lead's | 1; 3.4; 9 items 4 and the not-claimed list |
| the rule step has no gate (pairing, sign, `t`, answer) | HOLES 4 | gate G-RULE runs every section 10 plant through the instrument's rule code, with the plant CAL's sign flipped; serves every rule's VOID | 6; 7; 10; every rule's VOID list |
| R7d's plant convicts only if the unread trained channel exceeds 0.1 | HOLES 5, BARS 7 (agree) | R7c's planted-channel weights (about 0.985 by construction) offered as the starts | 6 (R7d) |
| target-only files of the stride, T and H rules are never tied to their windows | HOLES 6 | the full logp of each rule's first 64 windows is exported; C2 applies to it; new gate C3b ties the target-only file to it bit for bit and checks that the bits are smallest against `win[p + 1]`, with a planted one-row shift | 2 (files); 6 (C2, C3b); 9 (needs) |
| regenerated starts assumed equal to the trainer's | HOLES 7 | gate C6: sha256 of the drawn-again seed-9 start equals the trainer's step-0 HRT1 file, plant a start from the "windows" key; asked of CIRISHolon's side | 2; 6 (C6); 9 (needs) |
| AGREE's stacked positions centred together read the position split | HOLES 8, RELATIONAL 2 (agree; RELATIONAL blocks) | both reviewers' stronger option: stake CKA centred within each position; ORIGIN-1's form and each position alone printed; the departure in section 9 item 3 | 3.3; 9 item 3 |
| C4's only plant breaks FAR | HOLES 9 | one asymmetric plant a paired rule in C4, and G-RULE covers the rule step | 6 (C4) |
| files kept outside the repository; `rerun:` rebuilds only the instrument | HOLES 10 | what is kept in `experiments/kindscope/beatq1_data/` named (manifests with sha256, exporter command and commit; `starts.u64`; both instruments' JSON; gate numbers; reads log); `experiments/kindscope/beatq1_exports.sh` holds the 60 exporter commands and is the first half of `rerun:` | stake block; 9 |
| labels "derived" and "simulations" outside the four | HOLES 11 | simulated rates labelled measured on named made noise models; `p/(n+p)`, `E0` and R7f's tolerance labelled wagers until their gates read them; cited bounds labelled proved | 5 |
| READ.md is not on the plan's branch | HOLES 12 | READ.md cited by blob hash (1ba566b4…) and branch; bringing it onto this branch in its own commit before the freeze is section 9 item 9 (this mend commits the plan alone, as step 4 asks) | header; 9 item 9 |
| arm (a) differs from (b) in three things; no answer can be laid to one | HOLES 13, RELATIONAL 8 (agree) | stated in section 2, under MEM and CHANNEL, and in the not-claimed list; arm (e) named as the run that separates sharing and the turn | 2; 3.2; 3.4; 9 |
| plants backing LEVEL are built where the rule reads them (H-PLANT-BY-CONSTRUCTION) (blocks) | RELATIONAL 1 | carried plants one state below each paired rule's read on the exploring pair's real files: R5d (FAR, a step along the target's gradient at stage 15 pushed through R7f's read-out), R6c (MEM, the same on T windows), R7g (AGREE, made ten-model stage-15 sets with noise of known size), R7h (CHANNEL, a planted channel in (a)'s trained weights), R8d (CAL, `ln_f` scaled so logits are times 2); each must return A-MORE, its swap A-LESS, and the empty plant LEVEL where the slots can be equal; section 8's M-PLANT-OBS row rewritten and H-PLANT-BY-CONSTRUCTION named | 6; 8; 10 |
| row 7's reader is not the model's read-out; CKA weighs row norms `ln_f` discards (blocks) | RELATIONAL 2 | the state set is the stage-15 stream after `ln_f`, the vector the tied table reads, centred within each position; section 4 states the reader exactly (a fixed formula on the vector the model's read-out reads, not itself a reader); R7f ties that read-out to the exported logp | 2; 3.3; 4 |
| MEM's resolution is unread and MEM-LEVEL may be foregone; 8,000 of 24,000 draws; "drawn once" inexact (blocks) | RELATIONAL 4; BARS 4 disagrees on the look | all 24,000 draws in T and 24,000 in H; the overlap (about 27 %) stated, counted and `M` printed without it; the window-sampling error printed and, if larger than `|m|`, MEM-LEVEL reported as the instrument's resolution; R6c shows the pipeline returning MEM-A-MORE and MEM-A-LESS. The part "read `M` on the exploring pair before the freeze and restate MEM's chance" is not followed: BARS 4 asks that nothing staked be seen before the chances are fixed, `PROCESS.md` puts the instrument after the freeze, and a chance restated after seeing seed 9's `M` would be set with a value in view. I followed BARS on that point | 3.2; header ("What is fixed"); 0 ("Looked at") |
| between-seed agreement is not exercised on trained states; the null is the starts', not 0.1935 | RELATIONAL 3 | R7g carries an agreement difference through CKA and the jackknife; `A0` and `B0` named as AGREE's null and 0.1935 kept as R7b's formula check only; jackknife simulated with an outlying seed (0.063, 0.066) | 3.3; 6 (R7g) |
| the turn called orthogonal; it carries learned group scales | RELATIONAL 5, BARS 10 (agree) | section 0 says the turn is a permutation and a learned scale a group; CKA is invariant to the permutation only, and the scales are part of the state | 0; 3.3 |
| the LEVEL wording turns a power figure into an observation | RELATIONAL 6, BARS 3 (agree; BARS blocks) | every paired answer reported with `m ± 2.776 SE` (AGREE `G ± 2.776 SE`, approximate); LEVEL worded "the mean difference lies within twice its standard error"; 1.30 sd stated only as design power; AGREE's power simulated (0.24 to 0.68 at 2 sd of `G`, 0.49 to 0.84 at 3, 0.74 to 0.96 at 4) | 2; 3.3; 5 |
| no distribution-free null for the paired rules | RELATIONAL 7 | exact sign-flip p printed beside every paired `t`, with the 0.0625 floor stated; AGREE's exact permutation p over 252 splits | 2; 8; 9 item 2 |
| the window is a fresh reader, so "far" is at most 127 bytes | RELATIONAL 9 | stated in section 2's edges, section 4's row 2 and the not-claimed list | 2; 4; 9 |
| stride, T and H exports tied to arm and seed only by an unnamed sha | RELATIONAL 10 | C1 checks arm and seed against the directory, the weights sha against the canonical file, the tensor count, and that the 20 shas are distinct; plant: (a)'s stride export in (b)'s directory | 6 (C1) |
| relational row 1 labelled measured; "the byte table reads 4.44" has no source | RELATIONAL 11 | row 1 labelled by construction; the byte-pair table computed on the scoring text (3.311 bits a character) and cited in C5 | 0; 4; 6 (C5) |
| FAR's made plant has the wrong sign (blocks) | BARS 1 | P-FAR-UP subtracts `δ_s` from (a)'s second-mention bits (`d_s = +δ_s`); P-FAR-DOWN adds it | 10 |
| R5c's `F = 1` within 1e-12 cannot be met (blocks) | BARS 2 | first made file costs by bin alone (`1 + k` against `k`), so matching gives 1; tolerance 1e-6 from the f32 bound 9.5e-7; the position effect inside a bin stated under FAR (0.26 to 2.19 indices) | 3.1; 6 (R5c) |
| the LEVEL sentence is false; AGREE has no power statement (blocks) | BARS 3 | as RELATIONAL 6 above | 2; 3.3 |
| forms and chances could be chosen with seed 9's staked quantities in view (blocks) | BARS 4 | quantities, forms, bars, chances and expected answers fixed by this text and the lead's rulings before the freeze; instruments are built after the freeze, so nothing staked is printed on any model before then; what they print on the exploring pair is listed in the results as looked at; any later change is an amendment naming the value seen. At this mend arm_a.s9 exists and is unopened | header; 0 |
| S1's 1e-8 fails if an instrument computes in f32 | BARS 5 | the sheet and section 6 require every array cast to f64 before any arithmetic | 6; 7 |
| run count 48, not 44; 0.04 s a window has no source | BARS 6 | runs recounted with this mend's additions (60); cost at 0.10 s a window from the record the review cites (0.076 and 0.096); one exploring export timed and the cost restated before the staked run | 0; 9 |
| R7f's 1e-3 and R8c's 10 % underived; seeds unstated; R7c without `|channel|` | BARS 8 | R7f's tolerance the per-row f32 bound (Higham); R8c's four standard errors of 200 draws plus Goldstein's bound; every made set's seed stated; R7c's null on `|channel|` | 0; 6 |
| D1 reads no gap, so it is not MEM's dictionary control | BARS 9 | said so in 3.2; D1's T and H exports named as owed from CIRISHolon's side; if absent, the results say the issue's dictionary control was not read | 3.2; 9 (needs) |
| digest typo; first-mention counts by the plan's rule; "turn" wording | BARS 10 | digest written in full (…1d10d7144); 11,942 first mentions (48,075 letters) and 53 neither, recounted this mend; "the turn's permutation" | 0; 3.1; 3.3 |

## Mend 2: every point the independent read left open, and its fix

Reader: `study/forward/beat.quality/reviews/BEATQ1_READ_1.md` (verdict "fix first"). Draft 2, the plan as that reader
read it, is kept unchanged at `experiments/kindscope/drafts/PREREG_BEATQ1.draft2.md`. No rule was weakened: the stake
block's 24 answers, the chances, the expected answers and the `t = ±2` bars are unchanged; one gate (R8e) and one
`-VOID` condition (a value not finite) were added, and one plant (R8d) was made stronger.

| point left open | fix | where |
|---|---|---|
| The null's draw is undefined when a row's f64 sum of `exp(logp)` is under `u` (rows sum to one only within C2's `2.0e-5`); two instruments can settle it apart and turn S1 red | the reader's first option: each row's `exp(logp)` is divided by its own f64 sum before anything, and that `P` is used for `ECE`, the draws, `N̄`, `E0`, `K` and `ECE_top`; the draw takes the first byte whose cumulative is at least `u`, and if f64 rounding leaves the cumulative under `u` (at most about `256 × 1.1e-16`), the highest byte with `P > 0`. The same rule is in the sheet. New gate R8e: a made copy of the exploring (a)'s rows shifted to sum to `1 − 2.0e-5`, every `u` at `1 − 1e-6`; each instrument must draw a byte at every position, the rule's byte, and the two must agree; plant: the draw on the unnormalised row | 0 (the zero of one-bin error); 3.5; 6 (R8e; CAL's VOID list); 7 |
| C3 compares `score400` bits with the trainer's printed score and serves every rule, but no trainer prints a score for a start | C3's first half is scoped to trained models (seeds 1 to 5 and the exploring pair, each with its printed score line kept, as section 9 already asks); its second half (target-only equals the full file's target column) holds on every model, the starts included. A start's files are tied by C1 (weights sha256 equal to the start file's, windows equal to the text), C6 (the drawn-again start equals the trainer's own step-0 file, seed 9) and R7f, which now runs on every model's `score400` files, the starts included (stage 15 read out gives its logp) | 6 (C3, R7f) |
| The text counts come from a script neither named nor kept; the byte-pair recipe is unstated | the script is `study/forward/beat.quality/beatq1_textcount.py`, committed with READ in its own commit before this mend (section 9 item 9 owed READ's commit; it is now made); section 0 names its path and command and states the byte-pair recipe (pair counts over TinyStories-valid plus one half, rows normalised, mean `−log2 P(s[i + 1] given s[i])` over the 1,999,999 transitions of the scoring text as one stream). The script was run again at this mend and prints the counts section 0 states | header; 0; 9 item 9 |
| Nit: the mend-1 table says AGREE's power is 0.49 to 0.85 at 3 | corrected to 0.49 to 0.84, as section 3.3 gives it | Mend 1 table |
| Nit: R8d's `κ ≈ 2` plant rests on the exploring model's calibrating temperature not being near 1/2 | planted in both directions, far enough to hold unless that temperature lies outside 1/4 to 4: `κ_s = 4 (1 + 0.1 e_s)` and `κ_s = (1/4) (1 + 0.1 e_s)`, each must return CAL-A-WORSE, swapped CAL-A-BETTER, empty CAL-LEVEL | 6 (R8d) |
| Nit: a non-finite `t` falls to LEVEL | a per-model value, `d_s`, `m`, `SE` or `t` (for CALNULL an `ECE` or 95th percentile) that is not finite makes the rule read its `-VOID` word, checked with the gates; G-RULE adds a set with a NaN and one with an infinity, each must return `-VOID` (worded again in mend 3: `t` is formed only when `SE > 0`) | the paragraph after the stake block; 2 (common terms); 6 (G-RULE) |
| Nit: C1's TinyStories-valid digest is truncated | written in full, 94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4 | 6 (C1) |
| Nit: six unit numbers sit outside the numbers block | the size figures (52 MB, 79 MB, 8 to 12 MB, 8 MB, 197 MB, 49 MB, 4.1 GB), the 95 % of the interval and C2's `2.0e-5` are entries of the numbers block, each with its derivation | 10 |
| RELATIONAL 4's look at seed 9 before the freeze (the reader found the reason given in mend 1 holds) | kept as mend 1 left it: nothing staked is printed on any model before the freeze; BARS 4 and `PROCESS.md` steps 6 and 7 put the instrument after it. The reader agreed | header ("What is fixed"); Mend 1 table |

## Mend 3: every point the second independent read left open, and its fix

Reader: `study/forward/beat.quality/reviews/BEATQ1_READ_2.md` (verdict "fix first"). Draft 3, the plan as that reader
read it, is kept unchanged at `experiments/kindscope/drafts/PREREG_BEATQ1.draft3.md`. No rule was weakened: the stake
block's 24 answers, the chances, the expected answers and the `t = ±2` bars are unchanged; no gate was removed, G-RULE
gained four sets and one plant, R8e gained one red condition, and no predictor was added.

| point left open | fix | where |
|---|---|---|
| The non-finite clause sends `SE = 0` to `-VOID` (`t = 0/0` or `±∞`), where section 2's `SE = 0` sentence sends it to LEVEL or a side; the empty plants of R5d, R6c, R7g and R8d (every `d_s` 0) must read LEVEL and would read `-VOID` | `t` is formed only when `SE > 0`; when `SE = 0` no `t` is formed or read and the `SE = 0` sentence decides; the finiteness check covers the per-model values, `d_s`, `m` and `SE`, and `t` when it is formed; the order is fixed (finiteness, then the branch on `SE`). AGREE follows the same two branches with `G` and its jackknife `SE` (R7g's empty plant gives every `G_(i) = 0`). G-RULE adds: five `d_s` all 0 return LEVEL, five equal positive `d_s` (0.02) return A-MORE (CAL-A-BETTER), for FAR, MEM, CHANNEL and CAL; for AGREE, all sets at 0.50 return LEVEL and the constant set with `G = 0.10`, `SE = 0` returns AGREE-A-MORE. New plant: `t` formed as `m / SE` without the `SE = 0` branch (the zero sets then read `-VOID`) | the paragraph after the stake block; 2 (common terms); 3.3 (the standard error); 6 (G-RULE) |
| R8e says each shifted row's f64 sum is "`1 − 2.0e-5`", exactly; in f32 the shift is rounded and the rows already differ from one by up to C2's bound | "about `1 − 2.0e-5`", with the reason; the condition the plant needs is written: a shifted row's f64 sum under `u = 1 − 1e-6`, which holds for every row whose own sum is under `1 + 1.66e-5` (a margin of `3.4e-6` inside C2's bound, after `2.4e-6` for the rounding of the shifted entries); the gate prints the count of such rows and is red if it is zero | 6 (R8e) |
| The calibration null's seed `20261224 + 1000 × arm + seed` holds C4 and R8d green only if `arm` is the model's own arm, not the slot it is read in | stated: `arm` and `seed` are read from the model's export's manifest.json, never from the slot; so a model's null is the same draw in either slot, in C4 and in R8d's empty plants. The same in the sheet's parameters | 3.5 (the sampling null); 7 (the sheet) |
| The goal of 2026-12-24 points the judging at the fast predictors (CIRISHolon's kernel process, arm (f)) | not added here: they are BEATQ-3's, a plan of its own; one sentence in "what is not claimed" says so | 9 (what is not claimed) |

## Mend 4: every point the third independent read left open, and its fix

Reader: `study/forward/beat.quality/reviews/BEATQ1_READ_3.md` (verdict "fix first"). Draft 4, the plan as that reader
read it, is kept unchanged at `experiments/kindscope/drafts/PREREG_BEATQ1.draft4.md`. No rule was weakened: the stake
block's 24 answers, the chances, the expected answers and the `t = ±2` bars are unchanged; no gate was removed; every
rule's `-VOID` list is the stricter union of the two maps, so it voids on more red gates and on none fewer; R7h gained
an empty plant; no predictor was added.

| point left open | fix | where |
|---|---|---|
| The gate table and the rules' `-VOID` lists name different gates, so a red C2, C3, C5, R7f or C3b, or a red C4 or R8d for CALNULL, gives two answers from one set of numbers | each rule lists its gates one by one, no range, and the table's column "serves" names the same sets. The stricter union is taken: CHANNEL adds C2, C3, C5; FAR, MEM and CAL add R7f; C3b is named for FAR and MEM in both places and for AGREE and CAL in neither (it reads only the stride, T and H target-only files, which AGREE and CAL do not read); CALNULL has its own list, CAL's gates, and the table's C4 and R8d rows name CALNULL; C6's row reads "all", as every list holds it; R7f's row names FAR, MEM and CAL. The paragraph after the stake block says the two are one map. Resulting sets: FAR C1, C2, C3, C3b, C4, C5, C6, R5a to R5d, R7f, G-RULE, S1; MEM C1, C2, C3, C3b, C4, C5, C6, R6a to R6c, R7f, G-RULE, S1; AGREE C1 to C6 without C3b, R7a, R7b, R7f, R7g, G-RULE, S1; CHANNEL C1 to C6 without C3b, R7c, R7d, R7e, R7h, G-RULE, S1; CAL and CALNULL C1 to C6 without C3b, R7f, R8a to R8e, G-RULE, S1 | the paragraph after the stake block; 3.1 to 3.5; 6 (C4, C6, R7f, R8d) |
| Nit: C4's floor `|d_s| ≤ 1e-12` has no `d_s` for AGREE | "for AGREE, `|G| ≤ 1e-12` and every `|G_(i)| ≤ 1e-12`" (with (a)'s files in both slots `A = B` and `A0 = B0`, so `G` and every `G_(i)` are zero up to rounding) | 6 (C4) |
| Nit: C4's MEM plant (draws shifted by one) is not caught if the shift is cyclic | "draws 1 to 23,999, draw 0 left out": a set of 23,999 windows, so its mean moves | 6 (C4) |
| Nit: R7h's two slots are two different trained models, so its catch rests on the other arm's unread channel level | the (b) slot is the unplanted exploring (a) weights, as R5d, R6c and R8d use the unplanted (a) files; swapped gives CHANNEL-A-LESS; the empty plant (both slots unplanted) must read CHANNEL-LEVEL; the general sentence on carried plants drops "where the slots can be the same", since every carried plant now has an empty plant; section 2's sentence on the empty plants names R7h | 6 (R7h, carried plants) |
| Nit: the rule that draws the `score400` starts is not given, though C1 recomputes them | `numpy.random.default_rng(20261208).choice(len − 128 − 2, 400, replace=False)` on the 2,000,000-byte scoring text, as `origin_measure.py` lines 69 and 70 draw them (`T = 128`, `origin_train.py` line 21); in section 2 and in the sheet | 2 (window rules); 7 (the sheet) |
| Nit: the fast predictors "are read by BEATQ-3", and the reader found no BEATQ-3 plan in the worktrees | "are left to BEATQ-3", with one sentence that the goal of 2026-12-24 points the judging at them and that their reads get their rules and freeze in BEATQ-3; this plan adds no predictor | 9 (what is not claimed) |

## Mend 5: every point the fourth independent read left open, and its fix

Reader: `study/forward/beat.quality/reviews/BEATQ1_READ_4.md` (verdict "fix first"). Draft 5, the plan as that reader
read it, is kept unchanged at `experiments/kindscope/drafts/PREREG_BEATQ1.draft5.md`. No rule was weakened: the stake
block, its 24 answers, the chances, the expected answers and the `t = ±2` bars are unchanged; no gate was removed; R7f
now voids CALNULL in the table as it already did in CALNULL's list; R8c is narrowed to the models CAL and CALNULL read;
G-RULE gained four CALNULL sets and two plants. The change is held to the three blocking points, so that the text a
reader is asked to freeze moves as little as possible; the four nits are kept as they stand, each with its reason.
Every made set below was formed before the text was written, by scripts outside the repository (made `logp.f32` files
of 51,200 × 256 f32 for R8c; f64 arrays in memory for G-RULE's CALNULL sets).

| point left open | fix | where |
|---|---|---|
| 1. R7f is in CALNULL's `-VOID` list and its row in the gate table does not name CALNULL: two maps | the row's "serves" cell reads "AGREE; FAR, MEM, CAL and CALNULL". A script that reads each rule's `-VOID` list and each gate row's "serves" cell now finds the two maps equal on all 29 gates and six rules | 6 (R7f) |
| 2. R8c reads "on every model", which takes in the starts; a start's probabilities leave nineteen bins with `v_k = 0`, so Goldstein's sum is `0/0` and R8c is red, and a `v_k` a rounding residue below zero gives the root of a negative number | R8c reads "on every trained model" (CAL and CALNULL read only trained models). In 3.5 and in the sheet: a bin with no pair at a position adds nothing there; a `v_k` below zero is taken as zero; a bin with `v_k = 0` adds nothing to `E0` or to Goldstein's sum. Why that is exact and not a choice: `v_k = 0` means every `q_k` of the bin is 0 or 1, so its sum `Σ_pos (q_k − Y_k)` is 0 in every draw and adds exactly nothing to `N̄`; the tolerance is unchanged (four standard errors of 200 draws plus Goldstein's bound over the bins with `v_k > 0`). Formed on made files: a start-like file (logits normal, spread 0.3) has 19 bins with `v_k = 0`; without the rule the tolerance is NaN and R8c red, with it `|N̄ − E0| = 5.2e-12` under `1.95e-5`. Three trained-like files (largest probability up to 0.98; no bin empty) read `|N̄ − E0|` of `7.4e-6`, `1.1e-5` and `2.6e-4` against tolerances `8.2e-4`, `6.1e-4` and `8.6e-4`: green, the same with or without the rule; R8c's plant (the null from the uniform law) reads `|N̄ − E0|` 0.98, 1.69 and 0.98 against `5.0e-4`, `4.2e-4` and `4.0e-4`: red | 3.5; 6 (R8c); 7 (the sheet) |
| 3. No gate shows CALNULL returning CALNULL-SPLIT or CALNULL-ALL-UNDER; a count always ten, or taken against `N̄` in place of the 95th percentile, passes every gate | G-RULE gains four made sets of ten (`ECE`, 95th percentile, `N̄`), every model with `N̄ = 0.0100` and 95th percentile 0.0110: P-CALNULL-UNDER (`ECE` 0.0090) returns CALNULL-ALL-UNDER; P-CALNULL-SPLIT (five 0.0120, five 0.0090) returns CALNULL-SPLIT; P-CALNULL-EQUAL (`ECE` equal to the 95th percentile, the same f64 value) returns CALNULL-ALL-UNDER (equal is not over); P-CALNULL-BETWEEN (`ECE` 0.0105, between `N̄` and the 95th percentile) returns CALNULL-ALL-UNDER. With P-CALNULL-TEMP (CALNULL-ALL-OVER) and G-RULE's red-gate and non-finite sets (CALNULL-VOID), every answer of CALNULL is shown. Two plants, as the reader names them. The count taken against `N̄`: P-CALNULL-EQUAL and P-CALNULL-BETWEEN read CALNULL-ALL-OVER. The count always ten: all four read CALNULL-ALL-OVER. Formed in f64 on the stated sets: the right rule step returns ALL-UNDER, SPLIT, ALL-UNDER, ALL-UNDER and (on ten at 0.0120) ALL-OVER; each plant reads as stated. Section 10 names the four plants and the prereview block carries them | 6 (G-RULE); 10 |
| 4 (nit). C3b reads `win[p + 1 + o]` at `o = +1` and `p = 127`, index 129 | kept as it stands at this mend, held to the three blocking points; the reader marked it not blocking. It is put to the research lead with the proposed one-line fix ("over rows 0 to 126" for all three offsets) | not changed |
| 5 (nit). The five H lists have no named maker, and R6a does not require each list equal to the recomputed one | kept as it stands at this mend, for the same reason. C1 already requires `starts.u64` to equal the starts recomputed, H "from the list"; the reader's fix (name the command that writes the lists, R6a to recompute them) is put to the research lead | not changed |
| 6 (nit). `rerun:` does not name `experiments/kindscope/beatq1_b.py` | kept as it stands at this mend; the stake block is not touched by mend 5. Put to the research lead with the reader's two options | not changed |
| 7 (nit). R5d's (b) slot reads "the unplanted files" without "on the same 2,000 windows" | kept as it stands at this mend; R5d names the 2,000 windows for its (a) slot, and the reader marked it not blocking. Put to the research lead | not changed |

## Mend 6: every point the fifth independent read left open, and its fix

Reader: `study/forward/beat.quality/reviews/BEATQ1_READ_5.md` (verdict "fix first"). Draft 6, the plan as that reader
read it, is kept unchanged at `experiments/kindscope/drafts/PREREG_BEATQ1.draft6.md`. No rule was weakened: the stake
block (its answers, chances, expected answers, `runs:` and `rerun:` lines) is unchanged, no bar moved, no gate was
removed, no predictor was added. Every changed gate was formed first on made data, by scripts outside the repository
run through the slot wrapper: f32 files where the plan says files (target-only `15,503 × 128`, `logp64` of
`64 × 128 × 256`, H lists as u64), f64 arrays in memory for CKA. No model, weights file or export was opened. No new
tolerance was set: each gate keeps its stated one.

| point left open | fix | where |
|---|---|---|
| 1. C4's FAR plant, "the (b) slot's class map taken at index j + 1", changes nothing in `F`, which reads names, mentions and (name, bin) cells, never the three classes: `d_s = 0.0`, the plant not caught, and two teams can read the text two ways | the plant reads: "in the (b) slot each first- or second-mention letter at index j is read at index j + 1: its bits, its label and name, and the bin of j + 1". The reader's clause "(a letter at j = 128 dropped)" is written as what holds: a mention's letters lie at indices 1 to 127 (largest found on the scoring text: 127), so j + 1 lies inside the window and no letter is dropped. Formed on the scoring text's real mentions (339 names, 11,942 first and 3,296 second mentions) with (a)'s made file in both slots. Made file 1 (f32 log of uniform probabilities on 0.02 to 0.98, `default_rng(20261224 + 41)`): correct `d_s = 0.0` exactly (664 cells), green; plant `|d_s| = 0.0138` (667 cells), red. Made file 2 (a mention's first letter 4 bits, the rest 0.5, plus 0.01 a bin and 0.3 at a first mention): correct `d_s = 0.0`; plant `|d_s| = 0.0507`, red. Both over the 1e-12 floor by more than nine orders | 6 (C4) |
| 2. Section 0's list of what was looked at omits the five-seed scores of both arms, says seed 1 is being trained again, and says `arm_b.s9.1500.bin` does not exist | the ten scores are listed as looked at (totals only, read from the trainer's printed lines; no state of seeds 1 to 5 opened), with the paired difference as the context file gives it (0.0285, standard error 0.0099, 2.87, four seeds of five; recomputed from the ten scores: mean 0.0285, standard error 0.00995), and the sentence that no chance, expected answer or bar was moved by them: the stake block's lines are those of draft 1 (the five kept drafts carry the same lines, checked by diff). The sentence on seed 1 being trained again is removed. The exploring pair's sentence says both files exist (19:50 and 20:41) and neither was opened. One line names the other totals of that context section (KN, KP, KD, arm (f)) as seen and not used | 0 (looked at) |
| 3. C4's AGREE floor cannot be formed on the exploring pair: `G` is a mean over pairs of seeds | section 6's opening reads: "before the staked run, AGREE's C4 runs on R7g's made sets, since the pair has one seed an arm and `G` needs pairs of seeds". Formed on made sets in R7g's form (five made trained sets of `σ = 0.5 (1 + 0.25 e_s)`, five made starts of `σ = 1.0`, anisotropic 800 × 192 in f64, `default_rng(20261224 + 42)`): the (a) slot in both slots gives `G` and every `G_(i)` exactly 0.0, green; the plant (the (b) slot's starts built from a made stage-11 start set with the same draws) gives `G = −0.1150`, largest `|G_(i)|` 0.1151, red | 6 (opening) |
| 4 (nit). C1 and section 3.5 read a `seed` member of `manifest.json`; section 9's needs do not ask for it, and the exporter as built writes `arm` and no `seed` (CIRISHolon armio.rs, `struct Manifest`, checked at lane/kg 8489378f) | section 9's needs name "a `seed` member beside `arm`" | 9 (needs) |
| 5a (nit). C3b at `o = +1` and row 127 reads index 129 | C3b reads "over rows 0 to 126 for all three offsets". Formed on a made `logp64.f32` over the scoring text's first 64 stride windows (the byte after each row given 0.6): rows 0 to 127 at `o = +1` raise an index error at 129; rows 0 to 126 give means 9.158, 0.737, 9.158 bits at `o` = −1, 0, +1, smallest at 0, green; the plant (row p written at p + 1) gives 0.8045, 9.0904, 9.1284, smallest at −1, red | 6 (C3b) |
| 5b (nit). No command writes the H lists, and R6a does not compare them with the recomputed ones | section 9 names the maker, `python3 experiments/kindscope/beatq1.py --hlists --seeds 1,2,3,4,5,9 --out /home/user/runs/beatq1/hlists`, the first line of `experiments/kindscope/beatq1_exports.sh`; R6a requires each seed's H list file equal, element for element, to the list recomputed from the seed's draws by section 3.2's rule. Formed with 24,000 made draws standing in for a seed's (`default_rng(20261224 + 61)`, the port of rng.rs not exercised): 109,777 candidates qualify (the plan's 0.728 gives about 109,700); the list written and read back as u64 equals the recomputed one with no start within 129 bytes of a draw, green; R6a's plant (the list built against another seed's draws) is not equal and holds 6,487 starts within 129 bytes of a draw, red | 6 (R6a); 9 (what is kept) |
| 5c (nit). `rerun:` does not name `experiments/kindscope/beatq1_b.py` | the reader's second option, so the stake block stays as it is: section 9 says `experiments/kindscope/beatq1.py`, the second half of `rerun:`, runs `experiments/kindscope/beatq1_b.py` on the same exports for gate S1 and reads its JSON | 9 (what is kept) |
| 5d (nit). R5d's (b) slot does not say "on the same 2,000 windows" | R5d's (b) slot reads "the unplanted files on the same 2,000 windows". The gate's arithmetic is unchanged; no made data is needed for the words | 6 (R5d) |

## Mend 7: every point the sixth independent read left open, and its fix

Reader: `study/forward/beat.quality/reviews/BEATQ1_READ_6.md` (verdict "fix first"). Draft 7, the plan as that reader
read it, is kept unchanged at `experiments/kindscope/drafts/PREREG_BEATQ1.draft7.md` (byte for byte, checked by
`cmp`). No rule was weakened: the stake block is byte-identical to draft 7's (`cmp` of the two blocks, each the lines
from the first fence to the second), no bar, chance or expected answer moved, no answer or gate was dropped, no
predictor was added. The ledger was made by `python3 -I /home/user/briefs/tools/seen_ledger.py` at 23:17:09 UTC and
committed alone before this mend. No model, weights file or export was opened; line 5 of
`/home/user/runs/kn/place.txt` was read to state its arm (b) total.

| point left open | fix | where |
|---|---|---|
| 1. Section 8's G-SECOND-READ says "nothing is printed on the exploring pair before the freeze", which section 0 and `/home/user/runs/kn/place.txt` contradict; section 0's KP line has no domain (blocks a freeze) | G-SECOND-READ reads the reader's words: "no instrument of this side prints on the exploring pair before the freeze; the totals and bits by place CIRISHolon's side printed on it are listed in section 0 and on the ledger". Section 0's ledger paragraph and its exploring-pair line state the same fact in the same words, "No instrument of this side prints on the exploring pair before the freeze". Section 0's KP line: "bits by place (KP) of arms (a) and (b) at seed 9, the exploring pair (`/home/user/runs/kn/place.txt`, lane/kn 90236eef), whose line 5 also holds arm (b) at seed 9, 1.6734" | 8 (G-SECOND-READ); 0 (the ledger, looked at) |
| 2 (nit). C4 serves CALNULL with no CALNULL clause | C4's criterion adds "CALNULL through CAL's floor and null, which it shares". CALNULL's answer under a red C4 is unchanged: C4 is in its `-VOID` list | 6 (C4) |
| 3 (nit). "its label and name" in C4's FAR plant reads two ways | the plant reads "its bits and the bin of j + 1, keeping its own label and name". Evidence that it convicts: read 6 found that either reading moves the bits, so `d_s ≠ 0`; on mend 6's made file 1 each byte's probability is drawn from its own uniform law, so the bits at j + 1 differ from those at j at every mention letter, and on made file 2 they differ at each mention's first letter (4 bits against 0.5), so the reading kept moves `F` in the (b) slot | 6 (C4) |
| the ledger (this mend's brief) | section 0 gains the paragraph "The ledger": where it is, the tool and its time, that every file it lists is treated as seen, that the chances and expected answers are draft 1's (276edfd6d121dc0a5f94b6d72b366c98d9fd81d1, 2026-12-24 19:42:32 UTC), that 2 ledger files were written before that time and 104 after (the first after `/home/user/runs/kd/pair.txt`, 21:28:33), that the ledger is made again by the same command and committed alone immediately before the freeze is asked, and that the freeze commit changes only the status lines. The "Looked at" heading names the ledger | 0 |
| sentence: "so nothing staked is printed on any model before then" | "so no instrument of this side prints a staked quantity on any model before then; what CIRISHolon's side prints is on the ledger (section 0)" | opening, "What is fixed by this text" |
| sentence: "no weights file, state or per-position file of seeds 1 to 5 was opened by this side" | "... was opened by this side before mend 7 (23:17 UTC)" | 0 |
| sentence: "(the five kept drafts carry the same lines)" | "(the seven kept drafts carry the same lines)"; the chance and expected lines of drafts 1 to 7 have one md5 | 0 |
| sentence: "The other totals of that context section, seen and not used ... no file of the pair was opened by this side" (it named only the round-2 totals) | names the round-3 totals as well (arm (f) at 1,500 steps 1.5379, arms (d) and (e), arm (b) at seeds 11 and 12, the 375-step totals, KE, KC, KG's bar side) and "every other file on the ledger"; ends "no file of the pair was opened by this side before mend 7 (23:17 UTC)" | 0 |
| sentence: "At mend 6 both files exist ... Neither has been opened by this side. No instrument exists yet" | "Neither had been opened by this side at mend 7 (23:17 UTC). No instrument of this side prints on the exploring pair before the freeze; the instruments are built and gated on this pair after it" | 0 |
| sentence: "the spread of `F` across seeds is unread" | "the spread of `F` across seeds is printed by no instrument of this side before the freeze" | 3.1 |
| sentence: G-SECOND-READ's "nothing is printed on the exploring pair before the freeze" | point 1 above | 8 |

The mend tables of mends 1 to 6 are the record of what each reader read and are not changed; their sentences that
name a state at that mend ("says seed 1 is being trained again") describe the drafts they answered.
