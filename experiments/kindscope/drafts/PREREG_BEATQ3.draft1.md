# BEATQ-3: does a fast predictor keep what makes a text follow, or only its spelling (issue 45, rows 5, 6 and 8, on the fast predictors). DRAFT, not frozen

DRAFT, not frozen. Committed alone, before any code (`PROCESS.md`, a registration's life, step 1). Written from
`study/templates/PREREG_TEMPLATE.md`, in the form of `experiments/kindscope/PREREG_BEATQ1.md` (BEATQ-1, DRAFT, read at
its mend 2, commit 3d6053d on branch plan/beatq1). BEATQ-3 uses BEATQ-1's classes, mentions, cells, windows, the
quantity `F`, the memorisation gap `M` and the calibration quantity, on other files. Every definition this plan uses is
copied into its own text below, so the plan stands alone if BEATQ-1 changes before either is frozen. Where this text
and BEATQ-1's differ, this text governs BEATQ-3.

```
task: issue #45, rows 5, 6 and 8, on the fast predictors
experiment: kindscope.beatq3
status: DRAFT
rule.KFAR.answers: KFAR-SPELLER | KFAR-LEVEL | KFAR-CARRIER | KFAR-VOID
rule.FFAR.answers: FFAR-SPELLER | FFAR-LEVEL | FFAR-CARRIER | FFAR-VOID
rule.KHALF.answers: KHALF-MOST | KHALF-SPLIT | KHALF-LESS | KHALF-VOID
rule.FHALF.answers: FHALF-MOST | FHALF-SPLIT | FHALF-LESS | FHALF-VOID
rule.KCAL.answers: KCAL-WORSE | KCAL-LEVEL | KCAL-BETTER | KCAL-VOID
rule.FCAL.answers: FCAL-WORSE | FCAL-LEVEL | FCAL-BETTER | FCAL-VOID
rule.KMEM.answers: KMEM-MORE | KMEM-LEVEL | KMEM-LESS | KMEM-VOID
rule.FMEM.answers: FMEM-MORE | FMEM-LEVEL | FMEM-LESS | FMEM-VOID
expected: KFAR-SPELLER; FFAR-LEVEL; KHALF-LESS; FHALF-MOST; KCAL-LEVEL; FCAL-LEVEL; KMEM-LESS; FMEM-LEVEL
chance.KFAR-SPELLER: 0.55
chance.KFAR-LEVEL: 0.25
chance.KFAR-CARRIER: 0.10
chance.KFAR-VOID: 0.10
chance.FFAR-SPELLER: 0.25
chance.FFAR-LEVEL: 0.55
chance.FFAR-CARRIER: 0.15
chance.FFAR-VOID: 0.05
chance.KHALF-MOST: 0.05
chance.KHALF-SPLIT: 0.10
chance.KHALF-LESS: 0.75
chance.KHALF-VOID: 0.10
chance.FHALF-MOST: 0.60
chance.FHALF-SPLIT: 0.15
chance.FHALF-LESS: 0.20
chance.FHALF-VOID: 0.05
chance.KCAL-WORSE: 0.30
chance.KCAL-LEVEL: 0.35
chance.KCAL-BETTER: 0.25
chance.KCAL-VOID: 0.10
chance.FCAL-WORSE: 0.20
chance.FCAL-LEVEL: 0.55
chance.FCAL-BETTER: 0.20
chance.FCAL-VOID: 0.05
chance.KMEM-MORE: 0.05
chance.KMEM-LEVEL: 0.30
chance.KMEM-LESS: 0.55
chance.KMEM-VOID: 0.10
chance.FMEM-MORE: 0.20
chance.FMEM-LEVEL: 0.60
chance.FMEM-LESS: 0.15
chance.FMEM-VOID: 0.05
runs: 5 seeds of each of K (the kernel's process alone, tables by descent) and F (arm (f), 1,500 steps), each paired by seed with arm (a) at 1,500 steps; F at 500 steps and the byte-pair floor P printed; the exploring seed 9 for the gates only
rerun: bash experiments/kindscope/beatq3_exports.sh && python3 experiments/kindscope/beatq3.py --exports /home/user/runs/beatq3 --a-exports /home/user/runs/beatq1 --seeds 1,2,3,4,5 --out experiments/kindscope/beatq3_result.json
frozen at: not frozen
```

A red gate means no rule it serves is read. That rule's answer is then its `-VOID` word, recorded as
`rule.NAME: NAME-VOID` with the gate's id and the number that failed (section 6 maps gates to rules). In every rule
the `-VOID` condition is checked first, and the other answers are read only when it does not hold. A rule's `-VOID`
condition also holds when any value it reads (a class mean, `F`, a share, a denominator or its standard error, `d_s`,
`m`, `SE`, `t`, `M`, `Q`, a null's mean) is not a finite number, and when a share's denominator is under its floor
(section 3.2).

**What is fixed by this text, and when.** The predictors, quantities, classes, floors, bars, chances and expected
answers are those of this text and of the research lead's rulings on section 9's items, taken before the freeze. One
item is named by CIRISHolon's side before the freeze and goes into this text by the mend, not after it: the shape of
the process K (`k`, the mode, `n`), the one CIRISHolon reports as its best on the exploring seed 9 (section 2). The
instruments are built after the freeze, so no class split of any predictor is printed before then. What the
instruments print on the exploring seed when they are built is listed in the results as looked at before the staked
read. A change after the freeze is an amendment and names the value seen.

## 0. What is on record, read first

**Why this plan.** The research lead's goal of 2026-12-24 is high speed reasoning on a mobile device (the context
file's last section; CIRISHolon's brief REASON.md part 6.3, read only). CIRISHolon is building predictors a phone can
run: the kernel's own process, 20,296 numbers at `k` = 30, 8,580 to 21,180 multiply-adds a byte against arm (a)'s
3,588,096, with its tables trained by descent on stories (CIRISHolon's line KD); and arm (f), a byte a frame, 1,228,800
multiply-adds a byte, a third of arm (a)'s (CIRISHolon's line RF). Bits a character alone do not say whether such a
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
- For a calibrated predictor the expected value of its calibration error equals that of its own sampling null exactly,
  so row 8 stakes the error less the null's mean.
- For a sum `S` of independent centred terms with variance `v`, `|E|S| − sqrt(2 v / π)| ≤ Σ E|X_i|³ / v` (Goldstein,
  Annals of Probability 38, 2010). Gate R8c's tolerance uses it.
- The process K is linear in its chart between reads: one sub-step is `c ← b[j] + E[v] (first sub-step only) + A[j] c`,
  and its read-out is `w0 + W c` before the softmax (REASON.md part 4.2, R4 and R6). What it can hold of a name 100
  bytes back is what a 30-number linear state carries through 100 to 1,500 sub-steps. Nothing here proves it holds
  none; the reading measures it.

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
  1 of (a) and (b) is being trained again and its two scores will be read (REASON.md part 6.2, "F2 on a second
  machine"). Seeds 1 to 5 of (a) and (b) on this machine are read for their scores alone until the research lead
  freezes RATCHET's plans; no instrument of this side opens them before then.
- The exploring pair, arms (a) and (b) on seed 9. At this writing (2026-12-24 20:40 UTC) the file
  /home/user/runs/explore/arm_a.s9.1500.bin exists (written 19:50) and arm_b.s9.1500.bin does not. The scheduler's
  logs of their runs, x9-a.log and x9-b.log in /home/user/sched/logs/, print their training and scores; this plan did
  not open them. The logs f2-a-s1.log, f2-a-s2.log and f2-b-s1.log are there too, not opened by this plan.
- CIRISHolon's KD lane: at 20:40 UTC the directory /home/user/runs/kd/ does not exist, and no ag-kd-* log is in
  /home/user/sched/logs/ (the ten logs there are eq-b-native, eq-b-plain, f2-a-s1, f2-a-s2, f2-b-s1, r21-plants,
  r22-plants, scorecard-plants, x9-a and x9-b). So no score of the process K on the scoring windows has been printed,
  and none was looked at. Arm (f) likewise has no log. Whatever total bits the KD and RF lanes print on seed 9 before
  the freeze are looked at, and the mend lists each with its file. **The total bits are looked at; the class split is
  not**: no file of log-probabilities of any predictor was opened for this plan, and no class split of any predictor,
  the floor P included, was computed. The share and the class split of every predictor are first printed by the
  instrument after the freeze.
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

## 1. The question

Issue 45 (`study/forward/beat.quality/issues/RATCHET_45.md`, lines 82, 83 and 85) asks of F2's arms: "Does it need
far context?", "Does it generalise or memorise?" and "Is it honest about what it does not know?". BEATQ-1 asks them of
arm (a) against arm (b). BEATQ-3 asks them of the two fast predictors against arm (a), each predictor read on the same
windows by the same quantities:

| row | issue's words (line) | this plan's rules |
|---|---|---|
| 5 | far context: bits split inside a word, at a word's start, at a name's second mention (l.82) | KFAR, FFAR (where the predictor loses what arm (a) gains: far context against spelling); KHALF, FHALF (how much of arm (a)'s far-context gain it keeps) |
| 6 | the gap between training and held-out bits (l.83) | KMEM, FMEM |
| 8 | of the bytes given probability p, the share that occur (l.85) | KCAL, FCAL |

The question in one line: does a fast predictor keep what makes a text follow (a name read 20 to 127 bytes back), or
only its spelling (the next letter of a word)?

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
  trained by descent on TinyStories-valid under ORIGIN-1's recipe (1,500 steps of 16 windows of 128 predictions, AdamW
  3e-3, warm-up 100, cosine), at the shape CIRISHolon's KD lane reports as its best on the exploring seed 9 (one of
  `k` = 30 in mode 0 at `n` = 1, 5 or 15, or `k` = 32 in mode 1), trained again on seeds 1 to 5 at that shape. The
  shape is named in this text by the mend, before the freeze, with the file whose score chose it; if KD has not
  reported by then, the plan does not go to freeze (section 9). Read by the kernel's own calls: at each window
  `r_reset`, then for `p = 0 .. 127` `r_step(win[p])` and `r_logits`, row `p` the host's log-softmax of the logits,
  the distribution over byte `p + 1`. Each window is read from the chart at reset `c0`, so its context is the window's
  own bytes, as for every predictor here. K's training windows must be drawn by the trainer's window stream (key
  "windows", seed `s`, 16 a step), the same draws as arm (a) of seed `s` (section 3.4, gate R6a).
- **F, arm (f)** (REASON.md part 6.2): arm (a) with a position holding a beat of three symbols and a read at each
  frame's close, 1,100,035 numbers, on stories, seeds 1 to 5. Staked at 1,500 steps (F1500, the seconds of arm (a)).
  At 500 steps with the cosine over 500 (F500, the bytes of arm (a)) its files are read and every quantity printed,
  not staked (section 9, item 3, says why). On a scoring window of 129 bytes arm (f) reads 43 positions and drops its
  last prediction, so it is scored on the same 128 bytes as every predictor. Its training windows are arm (a)'s draws.
- **A, the reference**: arm (a) at 1,500 steps, seeds 1 to 5, BEATQ-1's own files (the same exports serve both
  plans).
- **P, the floor**: the byte-pair table counted on TinyStories-valid, each count plus one half, each row divided by its
  sum (CIRISHolon's K0). Row `p` of a window is `log P(· | win[p])`. The instrument forms P from the text; P has no
  seed.

**Pairing.** `K_s` against `A_s` and `F_s` against `A_s`, seed by seed, `s = 1 .. 5`. The floor P enters every share.

**What is measured is the predictor against arm (a), not reasoning.** Each answer is about K (or F) at its shape,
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
(`<pred>` one of `K`, `F1500`, `F500`) holds `manifest.json` (the predictor, its seed and steps, its weights' or tables'
sha256, for K the kernel module's sha256 and `k`, the mode and `n`, the text's sha256, the window rule, N, the command,
every file's sha256), `win.u8` (N × 129 bytes), `starts.u64`, and either `logp.f32` (N × 128 × 256 f32, natural log,
row p the distribution over byte p + 1) or its target-only form (N × 128 f32, the log-probability of byte p + 1 alone)
with the full form of the rule's first 64 windows (`logp64.f32`). All numbers little-endian. A's files are BEATQ-1's at
/home/user/runs/beatq1/a.s<seed>/<rule>/.

**Window rules** (the same starts as A's in every rule).
- `score400`: ORIGIN-1's 400 scoring windows, full logp. Row 8 and gates C2, C3, R8a to R8e.
- `stride:0:129:15503`: the 15,503 non-overlapping windows that tile the scoring text from byte 0, target-only. Row 5.
- `train:SEED:0:24000`: the 24,000 draws of the seed's run (1,500 steps × 16 slots), each the first 129 bytes of the
  drawn window, target-only. Row 6's set T.
- BEATQ-1's held-out list for seed `s` (24,000 starts in TinyStories-valid, each at least 129 bytes from every drawn
  start of the seed), target-only. Row 6's set H.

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
paired rule returns exactly one of its four words.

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
sit 0.26 to 2.19 indices later inside a bin than first mentions on the scoring text, BEATQ-1's count), which stays in
`F` and is the same for every predictor's text.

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
rule.** Otherwise the rule reads its `-VOID` word with the seed and the two numbers named.

Why four: a denominator four of its own standard errors from zero is at or under zero by window sampling with chance
under 3.2e-5 under the normal law, and the relative error it puts on a share is at most one quarter, so a share at the
half-way edge of section 3.4 moves by at most 0.125 from the denominator's noise at one standard error. The floor reads
the reference A and the floor P alone, never the predictor X, so no bar is set from the reading it grades. This is a
change from the design this plan started from, which derived the floor from the seeds' spread on the exploring pair's
class bits: the exploring pair is one seed of each arm and has no spread across seeds, and its class bits are not
computed before the freeze (section 0); the jackknife gives each seed's own error from its own windows. Gate D4 plants
denominators at 3 and at 5 standard errors.

### 3.3 KFAR and FFAR: does the predictor keep less at a seen name than inside words (row 5)

**The rule** (written for K; FFAR is the same with F1500 in place of K). `d_s = S_in(K_s) − S_far(K_s)`, the common
terms of section 2. KFAR-VOID when a gate it serves is red (C1 to C7, R5a to R5c, D1 to D4, R-P, G-RULE, S1), when
fewer than five seed pairs have files that pass C1, when a denominator is under its floor (section 3.2), or when a value
it reads is not finite. Otherwise:
- **KFAR-SPELLER** when `t > 2`: K keeps more of arm (a)'s gain inside words than at a seen name; it keeps the spelling
  and drops the far context.
- **KFAR-CARRIER** when `t < −2`: it keeps more at a seen name than inside words.
- **KFAR-LEVEL** otherwise: the mean difference of the two shares lies within twice its standard error.

**Why the bar sits where it does.** Twice the standard error of the paired difference is CIRISHolon's part 6.2 bar and
BEATQ-1's, set from no reading. A share of 1 is arm (a)'s and 0 is the pair table's, so `d_s` is in units of arm
(a)'s own gain, and it reads alike on any predictor whatever its total bits.

**Printed beside the answer, as description (no rule).** For every predictor and seed: `B_IN`, `B_ST`, `B_OT`, the
mean bits of first- and second-mention letters, `F`, every share, every denominator with its `se`; the same for F500
and for P; `S_st − S_far` with its `t`; `F` with every name weighted alike (names with at least 5 second mentions) and
`F` without "Lily" (KS-ONE-WORD-PAIR); a label-shuffle null for `F` on each predictor (200 shuffles of the
first/second label among the mentions of one name, a mention's letters kept together, seed
`default_rng(20261224 + 93)`), its 95th percentile beside `F_X`; and each predictor's total bits on `score400` and on
the stride windows, so the reader sees the split beside the total.

### 3.4 KHALF and FHALF: how much of arm (a)'s gain at a seen name does the predictor keep (row 5)

**The quantity.** `n_X` = the count of seeds `s = 1 .. 5` with `S_far(X_s) ≥ 1/2`.

**The rule** (written for K). KHALF-VOID under KFAR's VOID conditions that bear on `S_far` (gates C1 to C7, R5a to
R5c, D2, D4, D5, R-P, G-RULE, S1; fewer than five pairs; `D_far` under its floor; a non-finite `S_far`). Otherwise:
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
A's null is BEATQ-1's), 2 for K, 3 for F1500, 4 for F500. `N̄_X` is the mean of the 200 values of `ECE`. Its expected
value `E0 = (1/51,200) Σ_k sqrt(2 v_k / π)`, `v_k = Σ_pos q_k (1 − q_k)`, `q_k` the sum of `P` over the bytes of bin `k`
at a position.

**The quantity staked: the miscount above its own floor**, `Q_X = ECE_X − N̄_X` (BEATQ-1's `K`, renamed here so that it
is not confused with the process K). A calibrated predictor has `E[Q] = 0` whatever its sharpness.

**The rule** (written for K). `d_s = Q_K(s) − Q_A(s)`. KCAL-VOID when a gate it serves is red (C1 to C7, R8a to R8e,
G-RULE, S1), fewer than five pairs, or a value not finite. Otherwise **KCAL-WORSE** when `t > 2` (K's miscount above
its floor is larger than arm (a)'s), **KCAL-BETTER** when `t < −2`, **KCAL-LEVEL** otherwise.

**Printed beside it.** Raw `ECE`, `N̄`, `E0`, the 95th percentile of the null, the top-choice form (fifteen equal-width
bins on the largest `P`, lowest byte on a tie), the reliability tables, for every predictor including F500.

### 3.6 KMEM and FMEM: does the predictor hold its training windows more than arm (a) (row 6)

**Sets.** T, `train:SEED:0:24000`: the 129 bytes from the start of each of the run's 24,000 draws. H, BEATQ-1's
held-out list for the seed: candidates `129 i`, `i = 0 .. 150,749`, in the order of
`numpy.random.default_rng(20261224).permutation(150750)`, each kept when it lies at least 129 bytes from every one of
the seed's 24,000 drawn starts, the first 24,000 kept. Because K and F1500 draw arm (a)'s windows (section 2), T and H
are the same windows for X and A of a seed. Gate R6a holds it.

**The quantity.** `b_X(W)` = the mean over the set's windows of the window's mean bits over its 128 predictions. The
memorisation gap `M_X(s) = b_X(H) − b_X(T)`.

**The rule** (written for K). `d_s = M_K(s) − M_A(s)`. KMEM-VOID when a gate it serves is red (C1 to C7, R6a to R6c,
G-RULE, S1), fewer than five pairs, or a value not finite. Otherwise **KMEM-MORE** when `t > 2` (K's gap is larger
than arm (a)'s), **KMEM-LESS** when `t < −2`, **KMEM-LEVEL** otherwise. F at 1,500 steps trains on 385 symbols of each
draw where arm (a) trains on 129 bytes; FMEM reads the first 129 bytes of each draw for both, the part both trained on.

**Printed beside it.** Each predictor's `M` with its window-sampling standard error
`sqrt(var_H / 24,000 + var_T / 24,000)`; `M` without the T windows that share a byte with another draw of the seed;
the shift `b(S) − b(H)` with S the `score400` windows. F500 has no T and H export (section 9) and is not printed here.

## 4. The three relational rows

| | answer | by what proof or measurement |
|---|---|---|
| one thing or the set | The set. Every rule reads five seeds of a predictor paired with five seeds of arm (a), and its answer is about the predictor at its shape and recipe. Within a predictor each quantity is over a stated set: 1,077,623 IN bytes and the second-mention letters of 664 or so cells of 15,503 windows (KFAR, KHALF), 13,107,200 pairs (KCAL), 24,000 + 24,000 windows (KMEM). No answer is read from one predictor, one window or one name | by construction of the quantities in section 3 |
| which reader, kept or fresh | Each predictor's own read-out (its log-probabilities), kept; no reader is fitted. Each window is read from an empty context, a fresh context a window (K from `c0` after `r_reset`); the earlier mention lies at most 127 bytes back. The framed process, where arm (a)'s chart is handed to K through a fitted reader, is not read (section 9, what is not claimed) | by construction; gate C7 holds K's reset |
| the joint measured or not | Not measured, and not claimed. Each rule reads one quantity. The shares of KFAR and KHALF are read on the same files and are reported as two rules; no sentence of the results joins them, nor joins rows 5, 6 and 8, nor joins any answer to BEATQ-1's or BEATQ-2's | section 9, what is not claimed; the results' independent reader checks it |

## 5. Labels

- Every answer of the eight rules, whichever comes true, is **measured**, on this domain: the process K at the shape
  named, with tables trained by descent on TinyStories-valid under ORIGIN-1's recipe at 1,500 steps, seeds 1 to 5, run
  by `kernel_rsn.wasm` at the sha256 its manifest names; arm (f) at 1,500 steps, seeds 1 to 5; arm (a) at 1,500 steps,
  seeds 1 to 5; trained and read on this session's machine (4-core x86-64; f64 in the kernel, f32 files, f64
  arithmetic in the instrument); on the scoring text (bytes 80,000,000 to 81,999,999 of TinyStories-train) and, for
  KMEM and FMEM, windows of TinyStories-valid; at the windows section 2 names. A LEVEL answer says the mean difference
  lies within twice its standard error at five seeds and does not say the two are alike.
- **Nothing here says the process reasons, or that it does not.** A result says where its bits are lost, on these
  weights, this text and these windows.
- A `-VOID` answer is measured as a fact about the run (which gate or floor, which number) and says nothing about the
  predictors.
- The identities `S(A) = 1` and `S(P) = 0`, the zero of one-bin calibration error, the equal expectations of a
  calibrated predictor's `ECE` and its null's, and the propriety of the log score are **proved** and are gated, not
  measured. Goldstein's bound is a **proved** result cited.
- The power table is **measured** on a named made noise model (five normal seeds), not on any predictor. The 6/32 and
  0.625 of section 3.4 are **proved** for the stated binomial model.
- That a denominator at four jackknife standard errors is at or under zero with chance under 3.2e-5 is a **wager**
  that the jackknife's error is the window-sampling error of the denominator; gate D4 shows the floor acting, not that
  wager.
- What the descriptions print is measured and carries no answer word.

## 6. Gates and their plants

Every gate runs on made inputs and on the exploring seed 9 (A's and, where they exist, K's and F1500's seed-9 files)
before any read of seeds 1 to 5, and again in the staked run where it reads the staked files (C1, C2, C3, C3b, C5, C7,
R5a, R6a, R-P, R8c, S1). A plant is caught when its gate is red. A gate that does not convict its plant is a missing
test, and the run does not start. Made inputs have stated seeds, `default_rng(20261224 + 90 + i)` for the i-th made
set listed (D1 `+ 91`, D2 `+ 92`, R5b `+ 94`, R8a and R8b `+ 95`). Every array is cast to f64 before any arithmetic, in
both instruments. Made five-seed sets vary as `1 + 0.25 e_s` or add `σ e_s`, `e = (−1, −0.5, 0, 0.5, 1)`, so the
standard error is not zero unless a gate means it to be.

| gate | serves | numeric criterion | the planted fault it must catch, by an error in what it breaks |
|---|---|---|---|
| C1 files | all | every file's sha256 equals its manifest's; each manifest's predictor, seed and steps equal its directory's; for K, the kernel module's sha256 equals e791058e986a1e0c1572e1c62f56e01abccba113240c402b84f004d1780317ec (or the module the mend names) and `k`, the mode and `n` equal the shape this text names; the tables' or weights' sha256 of the 15 staked files (K, F1500, A, five seeds each) are distinct; the text's sha256 is the scoring text's or TinyStories-valid's (94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4); for every rule, `starts.u64` of X equals `starts.u64` of A of the same seed byte for byte, and `win.u8` equals the text's bytes at each start | one byte of a `logp.f32` flipped; an F1500 seed-2 export in the seed-1 directory; a K export at another `n` than the one named; a stride export whose starts begin at byte 1 |
| C2 rows sum to one | all | every row of every full `logp.f32` and `logp64.f32`: `|Σ_v exp(logp) − 1| ≤ 2.0e-5` (BEATQ-1's bound for an f32 log-softmax, `295 u = 1.76e-5` rounded up, u = 2⁻²⁴; K's host forms the log-softmax in f64 and its only error is the f32 rounding of each logp, under that bound) | logits written in place of logp; one window's rows multiplied by 1.001 |
| C3 bits match the producer | all | on every predictor of seeds 1 to 5 and 9, the instrument's bits a character on `score400` equals the producer's printed four-decimal score (KD's host for K, the trainer for F) within `5.2e-5`; the target-only file equals the full file's target column bit for bit on each rule's first 64 windows | the row read as the distribution over byte p instead of p + 1 |
| C3b target on its window | KFAR, FFAR, KHALF, FHALF, KMEM, FMEM | on each target-only rule's first 64 windows, the mean bits read against `win[p + 1 + o]`, `o` in −1, 0, +1, is smallest at `o = 0` | a made copy of an export with each window's rows moved one row on |
| C4 identity floor | all paired | each paired rule run with A's files in the X slot (labelled A, A's null seed): `|d_s| ≤ 1e-12` for every seed, and `S_in(A) = S_far(A) = 1` within 1e-12; P's files in the X slot give `S_in = S_far = 0` within 1e-12 | the X slot's `F` formed without the bin matching while the A slot's keeps it (`S_far(A)` in the X slot moves off 1) |
| C5 the predictors learned | all | every K, F1500 and F500 reads under 4.4466 bits a character on the stride windows (the byte table counted on TinyStories-valid reads 4.446643 there, section 0) | an export of uniform rows (8 bits a character) offered as K |
| C7 a fresh reader a window | all | on `score400` and on the stride rule of every predictor, for every pair of windows with the same first byte, row 0's 256 log-probabilities agree within `4.8e-6` nats (twice the f32 rounding of a logp of up to 40 nats, `2 × 40 × 2⁻²⁴`) | a made K export whose chart is carried from the end of window `w − 1` into window `w` (row 0 then depends on the window before) |
| R-P the floor | all | the instrument's P, formed from TinyStories-valid, reads 3.311155 bits a character on the predicted bytes of the stride windows within 1e-6 and 3.311175 on the scoring text as one stream within 1e-6 (section 0's counts) | P counted on the scoring text in place of TinyStories-valid (it reads lower); P counted without the half (a pair never seen gives an infinite cost) |
| R5a classes partition | KFAR, FFAR, KHALF, FHALF | the four classes, each formed from its own definition, are disjoint, sum to N × 128, and on the stride windows count 1,077,623, 355,348, 61,614 and 489,799 exactly | IN formed with the mention letters left in (IN and MN overlap, and IN counts 1,123,946, BEATQ-1's inside class, not 1,077,623) |
| R5b mention finder | KFAR, FFAR, KHALF, FHALF | BEATQ-1's made text of 40 windows with planted names (first and second mentions, a name cut at the window's end, a name at index 0, a partial earlier occurrence): the counts of first and second mentions and their letters equal the planted counts | a finder that counts a token ending at index 128 as whole |
| R5c matching | KFAR, FFAR, KHALF, FHALF | BEATQ-1's two made target files on the stride windows' real mentions. First: every first-mention letter costs `1 + k` bits and every second-mention letter `k`, `k` its bin: `|F − 1| ≤ 1e-6`. Second: every mention letter costs 1 bit for the four commonest names and 4 for every other: `|F| ≤ 1e-6` (f32 bound 9.5e-7, BEATQ-1 section 6) | `F` without the bin matching; `F` without the name matching (the second file reads −0.0376) |
| D1 a made speller | KFAR, FFAR | five made seed sets of target files on the stride windows, P, A and X each costed by class: P costs 3 bits on IN, 4 on ST and OT, 3.5 on every MN letter; A costs 1.5 on IN, 2.5 on ST and OT, 3 on first-mention letters and 1 on second-mention letters (`F_A = 2`, `F_P = 0`, `D_far = 2` with `se = 0`); the speller X equals A on IN, ST and OT and costs on a second-mention letter its first-mention cost less `2 x_s`, `x_s = 0.1 + 0.05 e_s` (`S_in = 1`, `S_far = x_s`, `d_s = 0.9 − 0.05 e_s`, `t = 50.9`). The rule returns SPELLER; X built the other way (P's costs on IN, A's at mentions, `S_in = 0.1 + 0.05 e_s`, `S_far = 1`) returns CARRIER | `d_s` formed as `S_far − S_in` (the speller reads CARRIER) |
| D2 a made level predictor | KFAR, FFAR | P and A as D1; X costs on IN half way between P and A, moved by `0.02 e_s` in share (`S_in = 0.5 + 0.02 e_s`), 3 on first-mention letters and 2 on second-mention letters (`F_X = 1`, `S_far = 0.5`): `d_s = 0.02 e_s`, `m = 0`, `t = 0`, LEVEL. The raw share of second-mention letters is `(3.5 − 2) / (3.5 − 1) = 0.6`, so a rule on it reads `d_s = −0.1 + 0.02 e_s`, `t = −14.1` | `S_far` formed from the raw mean bits of second-mention letters in place of `F` (the level predictor reads CARRIER) |
| D3 zero spread | KFAR, FFAR, KCAL, FCAL, KMEM, FMEM | five identical made seeds with `d_s = 0` return LEVEL; five with `d_s = 0.3` return the positive side (SPELLER, WORSE, MORE) | the rule step without the `SE = 0` branch (`t` is not finite and the rule reads VOID on a set that is not void) |
| D4 small denominator | KFAR, FFAR, KHALF, FHALF | made A files whose second-mention costs give `D_far` equal to 3 jackknife standard errors on one seed (the jackknife computed by the instrument on made per-group costs) read VOID; at 5 standard errors on every seed they read an answer that is not VOID; made A equal to P at mentions (`D_far = 0`) reads VOID | the floor test removed (the share is formed from a zero or small denominator and an answer is read) |
| D5 the half edge | KHALF, FHALF | made per-seed shares (0.5, 0.5, 0.9, 0.9, 0.9), each exactly representable, give `n = 5`, MOST; (0.1, 0.2, 0.3, 0.4, 0.45) give `n = 0`, LESS; (0.6, 0.7, 0.2, 0.3, 0.4) give `n = 2`, SPLIT | the count taken with `> 1/2` in place of `≥ 1/2` (the first set reads `n = 3`, SPLIT) |
| R5d carried plant, far | KFAR, FFAR | on the exploring A's stride target file (seed 9, BEATQ-1's export), made X files for five made seeds: every row that predicts a second-mention letter replaced by `log(λ_s exp(logp_A) + (1 − λ_s) exp(logp_P))`, `λ_s = 0.5 (1 + 0.25 e_s)`, every other row A's; the A slot is the exploring A's file for every made seed. The mixture is the exact target probability of the mixed distribution. The rule, through the file reader, the classes, the cells, the floor and `t`, returns SPELLER; the rows of IN bytes mixed in place of second-mention rows, CARRIER; X equal to A, LEVEL | the rule's shares read from the A slot for both (every set reads LEVEL) |
| R6a the drawn windows | KMEM, FMEM | for K and F1500 of every seed, `train:SEED:0:24000/starts.u64` equals A's of the same seed (BEATQ-1's port of SplitMix64 recomputes A's), and every H start lies at least 129 bytes from each of them | a K export whose draws come from another stream key (its starts differ from A's) |
| R6b planted memoriser | KMEM, FMEM | on a copy of the exploring A's T file with each target probability replaced by `(1 − w) p + w` (`w = 0.05`), the instrument's `M` rises by the bits the made file itself loses on T, within 1e-9 | T and H swapped in the instrument |
| R6c carried plant, memory | KMEM, FMEM | made X slots for five made seeds from the exploring A's T and H files, T's target probabilities replaced by `(1 − w_s) p + w_s`, `w_s = 0.05 (1 + 0.25 e_s)`, H unchanged; A slot the exploring A. The rule returns MORE; H changed in place of T, LESS; X equal to A, LEVEL | `M` formed as `b(T) − b(H)` (the plant reads LESS) |
| R8a calibrated made predictor | KCAL, FCAL | 20 made sets, the exploring A's `score400` probabilities with outcomes drawn from them: at least 15 of 20 read under their null's 95th percentile (fewer than 15 has chance 0.0003 if the instrument is right) | the outcome read at `win[p]` instead of `win[p + 1]` |
| R8b planted temperature | KCAL, FCAL | the same made outcomes with the probabilities at temperature 1.5 (logp / 1.5, normalised): all 20 read over their null's 95th percentile | an ECE over one bin (it reads zero for every predictor) |
| R8c null expectation | KCAL, FCAL | on every predictor, `|N̄_X − E0| ≤ 4 s / √200 + (1/51,200) Σ_k (Σ_pos E|X − q_k|³) / v_k` (BEATQ-1 gate R8c, Goldstein's bound) | the null drawn from the uniform law over 256 bytes |
| R8d carried plant, calibration | KCAL, FCAL | made X slots from the exploring A's `score400` logp: `logp κ_s`, normalised again, with `κ_s = 4 (1 + 0.1 e_s)` and, separately, `κ_s = (1/4)(1 + 0.1 e_s)`; A slot the exploring A; the X slot's null drawn from its own rows. Each direction returns WORSE; swapped, BETTER; X equal to A, LEVEL | `Q` formed without the null (raw `ECE`) and the sign of `d_s` flipped together (the plant reads BETTER) |
| R8e the draw on a short row | KCAL, FCAL | BEATQ-1's gate R8e: on a made copy of the exploring A's rows shifted by `ln(1 − 2.0e-5)` with every `u = 1 − 1e-6`, each instrument draws a byte at every position, the byte of section 3.5's rule on the normalised row, and the two instruments agree | the draw taken on the unnormalised row |
| G-RULE the rule step | all | every plant of section 10, entered as per-seed values and run through the instrument's own pairing, sign, `t`, count and answer code, returns the answer it must; a set with one gate red returns the `-VOID` word; a set with one value NaN and one with an infinity each return the `-VOID` word | KCAL's `d_s` taken as `Q_A − Q_K` (P-KCAL-UP reads BETTER) |
| S1 two instruments | all | the second instrument (section 7) agrees on every per-predictor number: class means, `F`, every share, denominator and `se`, `M`, `ECE`, `N̄`, `E0` within 1e-8 absolute; the null's 95th percentile within 1e-6; every class, cell and mention count exactly | the second instrument fed the exploring seed's files for one predictor (the counts agree and the bits do not) |

Reads of seeds 1 to 5 are counted (G-SECOND-READ): the instrument appends one line to
`experiments/kindscope/beatq3_reads.jsonl` for each file it opens; the staked run opens each once, and the second
instrument once more for S1.

## 7. The second instrument

A separate author, started outside the repository, builds `experiments/kindscope/beatq3_b.py` from the sheet
`experiments/kindscope/beatq3_sheet.md`. The sheet holds no value and states no rule under test: no bar, no answer word,
no `t`, no floor's factor, no expected value. It holds:

- **Arithmetic.** Every array cast to f64 before any arithmetic.
- **File formats.** `manifest.json` fields; `win.u8`; `starts.u64`; full `logp.f32` and `logp64.f32`; the target-only
  form; the directory layout for K, F1500, F500 and A; the window rules.
- **Quantities, as formulas.** Bits of a prediction; the names and the list; tokens, whole tokens, first and second
  mentions; the four classes IN, ST, MN, OT; the (name, bin) cells and `F`; the floor P from TinyStories-valid; the
  class means and the shares `S_in`, `S_st`, `S_ot`, `S_far`, `S_raw2`; the 20 jackknife groups and each
  denominator's `se`; the window-mean bits of a set, `M` and its window-sampling error; the normalisation of each row;
  `ECE` over all outcomes with twenty bins; `ECE_top` with fifteen; the null's draw rule and seeds; `N̄`, `E0` and `Q`.
- **Parameters.** Seeds 1 to 5 and 9; the null codes 0, 2, 3, 4; 200 draws; the seeds 20261224 and
  `20261224 + 1000 × code + seed`; the bin edges.
- **Output names.** One JSON file keyed `<pred>.s<seed>` (`pred` in `K`, `F1500`, `F500`, `A`, and `P` without a
  seed), with the fields `bits_score400`, `bits_stride`, `class_bits.{IN,ST,MN,OT,first,second}`, `class_counts`,
  `cell_counts`, `F`, `F_raw2`, `S_in`, `S_st`, `S_ot`, `S_far`, `S_raw2`, `D_in`, `D_in_se`, `D_far`, `D_far_se`,
  `bits_T`, `bits_H`, `M`, `M_se`, `ece_all`, `ece_top`, `null_mean`, `null_p95`, `E0`, `Q`.

The pairing, `t`, the count `n`, the floor test and the answers are formed by the first instrument alone from these
numbers, once S1 holds; gate G-RULE checks that step.

## 8. Lessons that apply

| misfit | what it says | what in this plan stops it |
|---|---|---|
| M-PLANT-OBS | plant on this carrier before reporting absence | R5d, R6c and R8d carry a difference of known sign through the file reader, the classes and cells, the floor, the null and `t` on the exploring seed's real files, and the rule must return each side and LEVEL; D1 and D2 do it on made files built to separate the speller from the carrier and the share on `F` from the raw share. K and F export no state RATCHET reads, so no plant here is one state below the read-out; that is said, not hidden |
| H-PLANT-BY-CONSTRUCTION | a plant put where the rule reads it recovers itself | the carried plants mix whole distributions at a class of rows and pass through the cells, the jackknife floor and the null; section 10's plants are rule-step checks (G-RULE) and are named so |
| M-ONE-MODEL-DELTA | beating one baseline earns "beats that baseline" | every answer is "K (or F) against arm (a)"; the floor P only scales the shares |
| H-POWER | a null at the real sample size must return the other outcome | the power table; the carried plants and G-RULE show each rule returning each answer at n = 5; D3 holds the zero-spread case; MEM prints its window-sampling error |
| M-BASE-RATE-OMITTED | an accuracy carries its base rate | every share is against P, the counting floor, and A; class counts and shares printed; `F`'s label-shuffle null; every `t` with its sign-flip p |
| M-FLOOR-UNSTAKED | every difference has an identity floor | gate C4, with `S(A) = 1` and `S(P) = 0` |
| KS-NULL-EXPECTATION | a null's expected value is derived before it is staked | `E0` for the calibration null (R8c); the binomial 6/32 for KHALF's answers under a coin model |
| KS-ONE-WORD-PAIR | a pooled effect can be one pair counted many times | `F` matched within a name; `F` without Lily and name-weighted printed |
| G-SECOND-READ | a test set read twice is not a test | seeds 1 to 5 opened once by the staked run; reads logged; no class split printed before the freeze |
| M-DEVICE-CLASS | the device class is part of the artifact | the kernel module's sha256, f64 in the kernel, f32 files, the exporter's commit in every manifest |
| G-REBUILT-AFTER-REMOVAL | one-shot removal under-reports what later layers recompute | this plan removes nothing; the framed process, which hands a chart over, is not staked |
| M-LONE-READ-FOR-A-JOINT, M-READER-LEFT-OUT, M-JOINT-NOT-MEASURED | one read for a joint; a fresh reader; a joint unmeasured | section 4: the set, the predictor's own read-out, no joint claimed |

## 9. What would stop the run, and what goes back to the research lead

**What stops the run.** A red gate stops the rules it serves; the failure is mended only by an amendment committed
alone before any rerun, saying what had been seen. Fewer than five seed pairs with passing files stops every rule of
that predictor. A result that is not one of the answers written here goes to the lead before anything is written.

**Each run's cost.** K's exports at 47,892 bytes a second (the kernel's slowest measured rate with the host's softmax,
section 0); F's at arm (a)'s cost, 0.10 s a window (BEATQ-1 section 0); A's files are BEATQ-1's and cost nothing more
here if BEATQ-1 runs first (otherwise BEATQ-1's costs for A's 20 exports). The instrument reads in minutes.

| run | bytes or windows a predictor | predictors | each run | all of them |
|---|---|---|---|---|
| K, `score400`, full logp | 51,200 bytes | 5 seeds and 9 | 1.1 s | 7 s |
| K, stride, target-only and the first 64 full | 1,984,384 bytes | 5 seeds and 9 | 41 s | 4.1 min |
| K, T and H, target-only and the first 64 full | 2 × 3,072,000 bytes | 5 seeds and 9 | 2.1 min | 12.8 min |
| F1500, `score400` | 400 windows | 5 seeds and 9 | 40 s | 4 min |
| F1500, stride | 15,503 windows | 5 seeds and 9 | 26 min | 155 min |
| F1500, T and H | 2 × 24,000 windows | 5 seeds | 80 min, as two runs of 40 min | 400 min |
| F500, `score400` and stride | 15,903 windows | 5 seeds | 26.5 min | 133 min |
| both instruments, every rule, nulls, plants | | | under 20 min | under 40 min |

No single run is over an hour. K's exports are 17 minutes in all. F's are about 11.5 hours of one core. The trainings
are CIRISHolon's: K's five at the named shape (CIRISHolon's word: a training of the process takes minutes; restated
from KD's own log when it prints) and F's ten (five at 1,500 steps, five at 500), at arm (f)'s cost on that side.

**What is kept in the repository**, under `experiments/kindscope/beatq3_data/`: every `manifest.json`, every
`starts.u64`, both instruments' JSON, the gates' printed numbers and `experiments/kindscope/beatq3_reads.jsonl`. The
exports stay outside, named by their sha256; `experiments/kindscope/beatq3_exports.sh` holds every exporter command,
one a line, and is the first half of `rerun:`. The class count of section 0 is committed as
`study/forward/beat.quality/beatq3_textcount.py`.

**For the research lead.**
1. The freeze is yours, after three reviews, a mend and an independent read.
2. Whether CIRISHolon's side is asked for the five KD seeds (the process at its seed-9 best shape, trained again on
   seeds 1 to 5 at 1,500 steps, drawing arm (a)'s windows) and for arm (f)'s ten seeds (1 to 5 at 1,500 and at 500
   steps), each with its exports in the layout of section 2, is yours to order.
3. F is staked at 1,500 steps and printed at 500. A phone pays the same multiply-adds a byte for both; the 1,500-step
   arm is the better trained of the two at that cost, and staking both would make the family ten rules (`1 −
   0.8839^8 = 0.63`). Staking F500 in its place or beside it is yours to rule before the freeze.
4. The milestone M1's wording (`study/forward/beat.quality/plan/GANTT.md`, line 12) names "F2's arms (a) and (b), five
   seeds". Whether it names the fast predictors too, so that BEATQ-3's answers count toward M1, is yours.
5. The shape of K is named by CIRISHolon's KD lane on seed 9 before the freeze. If KD reports no shape under the pair
   table, the shape with the lowest bits on the scoring windows is still named, and the plan still reads it: a
   predictor over the pair table has shares under zero, which the rules read as they are. Whether to read K at all in
   that case is yours.
6. Six rules on twice the standard error leave LEVEL by luck with chance 0.52 for at least one; a stricter bar or more
   seeds is your call, as for BEATQ-1.
7. The milestone ruling and issue 45's row 4 (section 1) bear on BEATQ-2, not on this plan.

**What the plan needs from CIRISHolon's side.** K's exports from a host that runs `kernel_rsn.wasm` with `r_reset` at
each window (rules `score400` full, stride, T and H target-only with the first 64 full, `starts.u64`, every file's
sha256 and the kernel's and tables' sha256 in the manifest, KD's printed score line kept); K's trainer drawing arm
(a)'s windows; F's exports in the same rules; the shape KD names on seed 9 with the file that chose it; seed 9's K and
F1500 exports for the gates where they exist.

**What is not claimed.**
- That the process K, or arm (f), reasons or does not. Each answer says where its bits are lost against arm (a).
- **The framed process** (the kernel's process with arm (a)'s chart handed over every 255, 15, 5 and 1 bytes;
  CIRISHolon's M6) is not staked here. It exists on the exploring pair only: the chart is arm (a)'s at seed 9, put
  through a reader fitted on that arm. A later plan would need: the framed process on seeds 1 to 5, which needs arm
  (a)'s stage files of those seeds (opened only after RATCHET's plans are frozen) and a reader fitted for each seed on
  windows apart from the scoring windows; a rule on `S(H)` by `H` with its bar written before the read; the reader's
  own share of the bits separated from the chart's (a reader fitted on a random chart of the same size as control);
  and gates holding the hand-over to the kernel's `r_set`.
- Anything against any reference but arm (a); F500 is printed, not tested.
- Anything at another shape, recipe, step count, text or machine, or on a phone: the cost figures are this machine's.
- That a LEVEL answer shows two predictors alike.
- That a name's second mention measures far context in general: it is one kind, at most 127 bytes back, on one text.
- Row 7 on any fast predictor, and any period, chart, key or law.

## 10. The draft's own arithmetic (read by `Audit/prereview_check.py`)

The paired stakes are on `t = m / SE`; their tables give the centre of each hypothesis, and section 3.0 the chance of
crossing a bar. The plants below are rule-step plants run by G-RULE. Paired plants are five-seed sets
`d_s = δ + σ e_s`, `e = (−1, −0.5, 0, 0.5, 1)`: `sd = 0.7906 σ`, `SE = 0.35355 σ`, and `σ = 0.01`, `δ = 0.02` gives
`t = 5.657`. D1's speller: `d_s = 0.9 − 0.05 e_s`, `SE = 0.017678`, `t = 50.9`. D2's level predictor: `t = 0` on `F`,
and on the raw share `d_s = −0.1 + 0.02 e_s`, `SE = 0.0070711`, `t = −14.14`. The half rules count seeds; D5's sets
give 5, 0 and 2.

```prereview
[
{"kind": "stake", "id": "KFAR", "quantity": "t of d_s = S_in(K_s) - S_far(K_s), five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "KFAR-SPELLER", "lo": 2.0}, {"name": "KFAR-CARRIER", "hi": -2.0}],
 "separates": [["keeps both alike", "speller"], ["keeps both alike", "carrier"], ["speller", "carrier"]],
 "table": [{"hypothesis": "keeps both alike", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "speller", "label": "true mean 4 SE", "reads": 4.0, "expect": "KFAR-SPELLER"},
           {"hypothesis": "carrier", "label": "true mean -4 SE", "reads": -4.0, "expect": "KFAR-CARRIER"}]},
{"kind": "plant", "id": "P-KFAR-UP", "stake": "KFAR", "lands": 50.9, "must": "KFAR-SPELLER"},
{"kind": "plant", "id": "P-KFAR-DOWN", "stake": "KFAR", "lands": -50.9, "must": "KFAR-CARRIER"},
{"kind": "plant", "id": "P-KFAR-ZERO", "stake": "KFAR", "lands": 0.0, "must": {"lo": -1.0, "hi": 1.0}},
{"kind": "stake", "id": "FFAR", "quantity": "t of d_s = S_in(F_s) - S_far(F_s), F1500, five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "FFAR-SPELLER", "lo": 2.0}, {"name": "FFAR-CARRIER", "hi": -2.0}],
 "separates": [["keeps both alike", "speller"], ["keeps both alike", "carrier"], ["speller", "carrier"]],
 "table": [{"hypothesis": "keeps both alike", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "speller", "label": "true mean 4 SE", "reads": 4.0, "expect": "FFAR-SPELLER"},
           {"hypothesis": "carrier", "label": "true mean -4 SE", "reads": -4.0, "expect": "FFAR-CARRIER"}]},
{"kind": "plant", "id": "P-FFAR-UP", "stake": "FFAR", "lands": 50.9, "must": "FFAR-SPELLER"},
{"kind": "plant", "id": "P-FFAR-DOWN", "stake": "FFAR", "lands": -50.9, "must": "FFAR-CARRIER"},
{"kind": "plant", "id": "P-FFAR-ZERO", "stake": "FFAR", "lands": 0.0, "must": {"lo": -1.0, "hi": 1.0}},
{"kind": "stake", "id": "D2-RAW", "quantity": "t of the far rule on gate D2's made level predictor, with S_far formed from raw second-mention bits",
 "margin": 1.0, "margin_reason": "a full unit of t from each bar",
 "regions": [{"name": "CONVICTED", "hi": -2.0}],
 "separates": [["share on F", "share on raw bits"]],
 "table": [{"hypothesis": "share on F", "label": "the staked form", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "share on raw bits", "label": "the planted fault", "reads": -14.14, "expect": "CONVICTED"}]},
{"kind": "plant", "id": "P-D2-RAW", "stake": "D2-RAW", "lands": -14.14, "must": "CONVICTED"},
{"kind": "stake", "id": "KHALF", "quantity": "count of the five seeds with S_far(K_s) at or over one half",
 "margin": 0.4, "margin_reason": "the count is a whole number; an edge half way between two counts is 0.5 from both, and 0.4 is under that",
 "regions": [{"name": "KHALF-LESS", "hi": 1.5}, {"name": "KHALF-MOST", "lo": 3.5}],
 "separates": [["keeps less than most", "keeps most"]],
 "table": [{"hypothesis": "keeps less than most", "label": "every seed under one half", "reads": 0, "expect": "KHALF-LESS"},
           {"hypothesis": "keeps most", "label": "every seed over one half", "reads": 5, "expect": "KHALF-MOST"},
           {"hypothesis": "straddles", "label": "two seeds over", "reads": 2, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-KHALF-MOST", "stake": "KHALF", "lands": 5, "must": "KHALF-MOST"},
{"kind": "plant", "id": "P-KHALF-LESS", "stake": "KHALF", "lands": 0, "must": "KHALF-LESS"},
{"kind": "plant", "id": "P-KHALF-SPLIT", "stake": "KHALF", "lands": 2, "must": {"lo": 1.5, "hi": 3.5}},
{"kind": "stake", "id": "FHALF", "quantity": "count of the five seeds with S_far(F_s) at or over one half, F1500",
 "margin": 0.4, "margin_reason": "the count is a whole number; an edge half way between two counts is 0.5 from both, and 0.4 is under that",
 "regions": [{"name": "FHALF-LESS", "hi": 1.5}, {"name": "FHALF-MOST", "lo": 3.5}],
 "separates": [["keeps less than most", "keeps most"]],
 "table": [{"hypothesis": "keeps less than most", "label": "every seed under one half", "reads": 0, "expect": "FHALF-LESS"},
           {"hypothesis": "keeps most", "label": "every seed over one half", "reads": 5, "expect": "FHALF-MOST"},
           {"hypothesis": "straddles", "label": "three seeds over", "reads": 3, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-FHALF-MOST", "stake": "FHALF", "lands": 5, "must": "FHALF-MOST"},
{"kind": "plant", "id": "P-FHALF-LESS", "stake": "FHALF", "lands": 0, "must": "FHALF-LESS"},
{"kind": "plant", "id": "P-FHALF-SPLIT", "stake": "FHALF", "lands": 2, "must": {"lo": 1.5, "hi": 3.5}},
{"kind": "stake", "id": "KCAL", "quantity": "t of d_s = Q_K(s) - Q_A(s), Q = ECE less its null's mean, five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "KCAL-WORSE", "lo": 2.0}, {"name": "KCAL-BETTER", "hi": -2.0}],
 "separates": [["no difference", "K worse"], ["no difference", "K better"], ["K worse", "K better"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "K worse", "label": "true mean 4 SE", "reads": 4.0, "expect": "KCAL-WORSE"},
           {"hypothesis": "K better", "label": "true mean -4 SE", "reads": -4.0, "expect": "KCAL-BETTER"}]},
{"kind": "plant", "id": "P-KCAL-UP", "stake": "KCAL", "lands": 5.657, "must": "KCAL-WORSE"},
{"kind": "plant", "id": "P-KCAL-DOWN", "stake": "KCAL", "lands": -5.657, "must": "KCAL-BETTER"},
{"kind": "stake", "id": "FCAL", "quantity": "t of d_s = Q_F(s) - Q_A(s), F1500, five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "FCAL-WORSE", "lo": 2.0}, {"name": "FCAL-BETTER", "hi": -2.0}],
 "separates": [["no difference", "F worse"], ["no difference", "F better"], ["F worse", "F better"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "F worse", "label": "true mean 4 SE", "reads": 4.0, "expect": "FCAL-WORSE"},
           {"hypothesis": "F better", "label": "true mean -4 SE", "reads": -4.0, "expect": "FCAL-BETTER"}]},
{"kind": "plant", "id": "P-FCAL-UP", "stake": "FCAL", "lands": 5.657, "must": "FCAL-WORSE"},
{"kind": "plant", "id": "P-FCAL-DOWN", "stake": "FCAL", "lands": -5.657, "must": "FCAL-BETTER"},
{"kind": "stake", "id": "KMEM", "quantity": "t of d_s = M_K(s) - M_A(s), five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "KMEM-MORE", "lo": 2.0}, {"name": "KMEM-LESS", "hi": -2.0}],
 "separates": [["no difference", "K holds more"], ["no difference", "K holds less"], ["K holds more", "K holds less"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "K holds more", "label": "true mean 4 SE", "reads": 4.0, "expect": "KMEM-MORE"},
           {"hypothesis": "K holds less", "label": "true mean -4 SE", "reads": -4.0, "expect": "KMEM-LESS"}]},
{"kind": "plant", "id": "P-KMEM-UP", "stake": "KMEM", "lands": 5.657, "must": "KMEM-MORE"},
{"kind": "plant", "id": "P-KMEM-DOWN", "stake": "KMEM", "lands": -5.657, "must": "KMEM-LESS"},
{"kind": "stake", "id": "FMEM", "quantity": "t of d_s = M_F(s) - M_A(s), F1500, five seeds",
 "margin": 1.0, "margin_reason": "a full unit of t between each hypothesis's centre and each bar; section 3.0 gives the chance of crossing",
 "regions": [{"name": "FMEM-MORE", "lo": 2.0}, {"name": "FMEM-LESS", "hi": -2.0}],
 "separates": [["no difference", "F holds more"], ["no difference", "F holds less"], ["F holds more", "F holds less"]],
 "table": [{"hypothesis": "no difference", "label": "true mean 0", "reads": 0.0, "expect": "BETWEEN"},
           {"hypothesis": "F holds more", "label": "true mean 4 SE", "reads": 4.0, "expect": "FMEM-MORE"},
           {"hypothesis": "F holds less", "label": "true mean -4 SE", "reads": -4.0, "expect": "FMEM-LESS"}]},
{"kind": "plant", "id": "P-FMEM-UP", "stake": "FMEM", "lands": 5.657, "must": "FMEM-MORE"},
{"kind": "plant", "id": "P-FMEM-DOWN", "stake": "FMEM", "lands": -5.657, "must": "FMEM-LESS"},
{"kind": "stake", "id": "D4-FLOOR", "quantity": "a seed's denominator in units of its own jackknife standard error (gate D4)",
 "margin": 0.5, "margin_reason": "the made denominators sit at 3 and 5 standard errors, one unit from the floor at 4; half a unit is under that",
 "regions": [{"name": "READ", "lo": 4.0}],
 "separates": [["over the floor", "under the floor"]],
 "table": [{"hypothesis": "over the floor", "label": "made at 5 se", "reads": 5.0, "expect": "READ"},
           {"hypothesis": "under the floor", "label": "made at 3 se", "reads": 3.0, "expect": "BETWEEN"}]},
{"kind": "plant", "id": "P-D4-LOW", "stake": "D4-FLOOR", "lands": 3.0, "must": {"hi": 3.5}},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "KFAR": ["KFAR-SPELLER", "BETWEEN", "KFAR-CARRIER"]},
 "branches": [{"id": "KFAR-VOID", "when": {"gate": ["fail"]}},
              {"id": "KFAR-SPELLER", "when": {"gate": ["pass"], "KFAR": ["KFAR-SPELLER"]}},
              {"id": "KFAR-LEVEL", "when": {"gate": ["pass"], "KFAR": ["BETWEEN"]}},
              {"id": "KFAR-CARRIER", "when": {"gate": ["pass"], "KFAR": ["KFAR-CARRIER"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "FFAR": ["FFAR-SPELLER", "BETWEEN", "FFAR-CARRIER"]},
 "branches": [{"id": "FFAR-VOID", "when": {"gate": ["fail"]}},
              {"id": "FFAR-SPELLER", "when": {"gate": ["pass"], "FFAR": ["FFAR-SPELLER"]}},
              {"id": "FFAR-LEVEL", "when": {"gate": ["pass"], "FFAR": ["BETWEEN"]}},
              {"id": "FFAR-CARRIER", "when": {"gate": ["pass"], "FFAR": ["FFAR-CARRIER"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "KHALF": ["KHALF-LESS", "BETWEEN", "KHALF-MOST"]},
 "branches": [{"id": "KHALF-VOID", "when": {"gate": ["fail"]}},
              {"id": "KHALF-LESS", "when": {"gate": ["pass"], "KHALF": ["KHALF-LESS"]}},
              {"id": "KHALF-SPLIT", "when": {"gate": ["pass"], "KHALF": ["BETWEEN"]}},
              {"id": "KHALF-MOST", "when": {"gate": ["pass"], "KHALF": ["KHALF-MOST"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "FHALF": ["FHALF-LESS", "BETWEEN", "FHALF-MOST"]},
 "branches": [{"id": "FHALF-VOID", "when": {"gate": ["fail"]}},
              {"id": "FHALF-LESS", "when": {"gate": ["pass"], "FHALF": ["FHALF-LESS"]}},
              {"id": "FHALF-SPLIT", "when": {"gate": ["pass"], "FHALF": ["BETWEEN"]}},
              {"id": "FHALF-MOST", "when": {"gate": ["pass"], "FHALF": ["FHALF-MOST"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "KCAL": ["KCAL-WORSE", "BETWEEN", "KCAL-BETTER"]},
 "branches": [{"id": "KCAL-VOID", "when": {"gate": ["fail"]}},
              {"id": "KCAL-WORSE", "when": {"gate": ["pass"], "KCAL": ["KCAL-WORSE"]}},
              {"id": "KCAL-LEVEL", "when": {"gate": ["pass"], "KCAL": ["BETWEEN"]}},
              {"id": "KCAL-BETTER", "when": {"gate": ["pass"], "KCAL": ["KCAL-BETTER"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "FCAL": ["FCAL-WORSE", "BETWEEN", "FCAL-BETTER"]},
 "branches": [{"id": "FCAL-VOID", "when": {"gate": ["fail"]}},
              {"id": "FCAL-WORSE", "when": {"gate": ["pass"], "FCAL": ["FCAL-WORSE"]}},
              {"id": "FCAL-LEVEL", "when": {"gate": ["pass"], "FCAL": ["BETWEEN"]}},
              {"id": "FCAL-BETTER", "when": {"gate": ["pass"], "FCAL": ["FCAL-BETTER"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "KMEM": ["KMEM-MORE", "BETWEEN", "KMEM-LESS"]},
 "branches": [{"id": "KMEM-VOID", "when": {"gate": ["fail"]}},
              {"id": "KMEM-MORE", "when": {"gate": ["pass"], "KMEM": ["KMEM-MORE"]}},
              {"id": "KMEM-LEVEL", "when": {"gate": ["pass"], "KMEM": ["BETWEEN"]}},
              {"id": "KMEM-LESS", "when": {"gate": ["pass"], "KMEM": ["KMEM-LESS"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "FMEM": ["FMEM-MORE", "BETWEEN", "FMEM-LESS"]},
 "branches": [{"id": "FMEM-VOID", "when": {"gate": ["fail"]}},
              {"id": "FMEM-MORE", "when": {"gate": ["pass"], "FMEM": ["FMEM-MORE"]}},
              {"id": "FMEM-LEVEL", "when": {"gate": ["pass"], "FMEM": ["BETWEEN"]}},
              {"id": "FMEM-LESS", "when": {"gate": ["pass"], "FMEM": ["FMEM-LESS"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "D2-RAW": ["CONVICTED", "BETWEEN"]},
 "branches": [{"id": "D2-RED-GATE", "when": {"gate": ["fail"]}},
              {"id": "D2-CONVICTED", "when": {"gate": ["pass"], "D2-RAW": ["CONVICTED"]}},
              {"id": "D2-MISSED", "when": {"gate": ["pass"], "D2-RAW": ["BETWEEN"]}}]},
{"kind": "branches",
 "outcomes": {"gate": ["pass", "fail"], "D4-FLOOR": ["READ", "BETWEEN"]},
 "branches": [{"id": "D4-RED-GATE", "when": {"gate": ["fail"]}},
              {"id": "D4-READ", "when": {"gate": ["pass"], "D4-FLOOR": ["READ"]}},
              {"id": "D4-VOID", "when": {"gate": ["pass"], "D4-FLOOR": ["BETWEEN"]}}]},
{"kind": "numbers", "cited": [
 {"value": "1.6291", "source": "study/forward/beat.quality/issues/RATCHET_45.md"},
 {"value": "1.6760", "source": "study/forward/beat.quality/issues/RATCHET_45.md"},
 {"value": "11,942", "source": "experiments/kindscope/PREREG_BEATQ1.md"},
 {"value": "3,296", "source": "experiments/kindscope/PREREG_BEATQ1.md"},
 {"value": "12,468", "source": "experiments/kindscope/PREREG_BEATQ1.md"},
 {"value": "1,123,946", "source": "experiments/kindscope/PREREG_BEATQ1.md"},
 {"value": "0.0376", "source": "experiments/kindscope/PREREG_BEATQ1.md"},
 {"value": "0.26 to 2.19", "source": "experiments/kindscope/PREREG_BEATQ1.md"},
 {"value": "0.10 s a window", "source": "experiments/kindscope/PREREG_BEATQ1.md"},
 {"value": "1,077,623", "source": "derived: this plan's class count of the scoring text (section 0's script)"},
 {"value": "355,348", "source": "derived: this plan's class count of the scoring text (section 0's script)"},
 {"value": "61,614", "source": "derived: this plan's class count of the scoring text (section 0's script)"},
 {"value": "489,799", "source": "derived: this plan's class count of the scoring text (section 0's script)"},
 {"value": "3.311155", "source": "derived: the byte-pair table counted on TinyStories-valid, mean bits over the predicted bytes of stride:0:129:15503"},
 {"value": "3.311175", "source": "derived: the same table on the scoring text as one stream (BEATQ-1's 3.311)"},
 {"value": "4.446643", "source": "derived: the byte table counted on TinyStories-valid, mean bits over the predicted bytes of stride:0:129:15503"},
 {"value": "47,892", "source": "literature: CIRISHolon engine/kernel/briefs/REASON.md part 6.3, branch claude/reason-tier-537 (read only)"},
 {"value": "63,556", "source": "literature: CIRISHolon REASON.md part 6.3"},
 {"value": "156,722", "source": "literature: CIRISHolon REASON.md part 6.3"},
 {"value": "3,588,096", "source": "literature: CIRISHolon REASON.md part 6.3"},
 {"value": "1,228,800", "source": "literature: CIRISHolon REASON.md part 6.3"},
 {"value": "20,296", "source": "literature: CIRISHolon REASON.md part 6.3"},
 {"value": "0.1161", "source": "derived: Student's law, 4 degrees, P(|t| > 2)"},
 {"value": "0.52", "source": "derived: 1 - (1 - 0.1161)^6"},
 {"value": "0.70", "source": "derived: 6 x 0.1161"},
 {"value": "0.63", "source": "derived: 1 - (1 - 0.1161)^8"},
 {"value": "0.1875", "source": "derived: 6/32, the binomial chance of 4 or 5 of 5 at one half"},
 {"value": "0.625", "source": "derived: 20/32, the binomial chance of 2 or 3 of 5 at one half"},
 {"value": "3.2e-5", "source": "derived: the normal law's upper tail beyond 4 standard deviations"},
 {"value": "4.8e-6", "source": "derived: 2 x 40 x 2^-24"},
 {"value": "50.9", "source": "derived: m = 0.9, SE = 0.05 x 0.35355, t = 0.9 / 0.017678"},
 {"value": "14.14", "source": "derived: 0.1 / (0.02 x 0.35355)"},
 {"value": "41 s", "source": "derived: 1,984,384 bytes / 47,892 bytes a second = 41.4 s"},
 {"value": "2.1 min", "source": "derived: 6,144,000 bytes / 47,892 bytes a second = 128 s"},
 {"value": "12.8 min", "source": "derived: 6 x 128 s"},
 {"value": "4.1 min", "source": "derived: 6 x 41.4 s"},
 {"value": "155 min", "source": "derived: 6 x 15,503 x 0.10 s"},
 {"value": "400 min", "source": "derived: 5 x 48,000 x 0.10 s"},
 {"value": "133 min", "source": "derived: 5 x 15,903 x 0.10 s"},
 {"value": "11.5 hours", "source": "derived: 4 + 155 + 400 + 133 minutes = 692 minutes"}]},
{"kind": "new_files", "paths": ["experiments/kindscope/beatq3.py", "experiments/kindscope/beatq3_b.py",
  "experiments/kindscope/beatq3_sheet.md", "experiments/kindscope/beatq3_result.json",
  "experiments/kindscope/beatq3_reads.jsonl", "experiments/kindscope/BEATQ3_RESULTS.md",
  "experiments/kindscope/beatq3_exports.sh", "study/forward/beat.quality/beatq3_textcount.py"]}
]
```

## What changed from the design this plan started from, and why

| change | why |
|---|---|
| `S_far` reads BEATQ-1's within-name saving `F`, not the raw bits of second-mention letters | a name's letters after its first are letters after letters, so spelling alone lowers their raw bits; `F` subtracts the name's own first-mention cost at the same bin. Gate D2 convicts the raw form (`t = −14.14` on a made level predictor) |
| a fourth class MN takes mention letters out of IN and ST | so that the spelling share and the far share read no byte in common |
| KHALF and FHALF have three answers (MOST at 4 or 5 seeds, LESS at 0 or 1, SPLIT at 2 or 3) | with two answers a straddle of the edge reads as "under" beside a predictor far under it |
| the denominator floor is `D ≥ 4 se`, `se` the jackknife over 20 groups of each seed's own windows | the exploring pair is one seed and gives no spread across seeds, and its class bits are not computed before the freeze; the jackknife reads A and P only, never the predictor graded |
| F is staked at 1,500 steps, F500 printed | the phone pays the same for both; ten rules raise the family figure to 0.63; the ruling is the lead's (section 9, item 3) |
| BEATQ-1's calibration `K` renamed `Q` | the letter K names the process |
| K and F must draw arm (a)'s training windows; K is reset at each window (gate C7) | so that T and H are the same windows for X and A, and so that every predictor reads a fresh context a window |
| a byte table bound in C5 (4.4466) in place of BEATQ-1's 3.0 | a fast predictor can read over 3.0 and still have learned; the byte table is the floor under which a predictor has used the byte before |
