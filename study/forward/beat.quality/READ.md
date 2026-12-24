# Issue 45: what is on record, read from the artifact (step 2, Read, task Q1)

Written for plan task Q1 (`study/forward/beat.quality/plan/GANTT.md` line 18). PROCESS.md step 2 asks me to check the
artifact that produced a number, not the prose that describes it. Every fact below was opened at its file and line.
Trees read: RATCHET `0537e334664e279c1bb9411b754844b74fb33ef5` (claude/beat-quality-45, shallow clone) and CIRISHolon
`2b5ac7977a8a9e8f110464ae6bd007b3135848ee` (claude/reason-tier-537, read only; its head moved to `6220144b` while I
wrote, which changes REASON.md only: its line numbers below are at `6220144b`, lines after 329 sit 4 lower there). **[tree]** marks *measured*: what a
file at those commits contains. Run values carry their run as the domain. TinyStories is not read here, and no
measure was run again: every number is read from a recorded JSON, text or code file.

The issue's eight rows are `study/forward/beat.quality/issues/RATCHET_45.md` lines 78 to 85. The claim is line 87.
What stands against the claim is line 89. "Follows RATCHET #43" is line 6. F2's seed-1 scores are line 25. [tree]

## 1. ORIGIN-1

**As registered** (`experiments/kindscope/PREREG_ORIGIN1.md`, frozen 2026-12-08, line 3). `sha256sum -c
PREREG_ORIGIN1.sha256` prints OK for all five files. [tree]
- Misfits: M-PLANT-OBS and M-ONE-MODEL-DELTA (line 5). "the four gates under Gates must hold on the staked run, or
  the run is VOID" (line 7). The ladder is init, noise, unigram, byteshuf, wordshuf, full, plus full_wide (init scale
  4), on seeds 1 and 2 (lines 20 to 33). The recipe is GoldWorm v6, 1,500 steps of 16 windows of 128 bytes, AdamW
  3e-3, trained on TinyStories-valid.txt (lines 36 to 40). [tree]
- Crediting (lines 46 to 50; `origin_report.py` lines 24 to 41). The spread is the largest |s1 − s2| over every
  condition except init and reference, so full_wide counts (line 27). MADE BY TRAINING needs |full − init| > 2 ×
  spread. If that fails, the credit is `init` when |init − full| ≤ 2 × spread and `not resolved` otherwise. When it
  holds, the credit goes to the first rung whose gain has the same sign and at least half the size. [tree]
- Gates (lines 72 to 75). G1: every gradient check < 0.01. G2: both full models < 3.0 bpb. G3: plant ≥ 0.3 and null
  p95 < 0.1. G4: |mean start w_channel| < 0.1. Lines L1 to L9 are at lines 79 to 88, with odds at line 94. [tree]
- Seen before the freeze: seed-9 models at 120 and 300 steps, on 200 windows of the training file (lines 56 to 61). [tree]

**As found.** *Measured*: the ORIGIN-1 run, twelve models of GoldWorm v6's architecture, one recipe, TinyStories,
scored on the frozen text. **VOID as frozen** (`origin_result.json` line 136 `"void": true`; `gates_hold.g1` false,
lines 119 to 124).
- G1 fired on **9 of 12** models, between 0.0105 and 0.0416. Above the bar: byteshuf.s1, full_wide.s1, wordshuf.s1,
  noise.s2, noise.s1, unigram.s2, unigram.s1, full.s1, full.s2. Below it: wordshuf.s2 0.0040, byteshuf.s2 0.0058,
  full_wide.s2 0.0065 (`origin_raw.json`, the `gradcheck` field of each model, for example line 40). **The results
  prose says "7 of 12 read 0.011 to 0.042"** (`ORIGIN1_RESULTS.md` line 11), and that does not match its own file. [tree]
- The results file argues that the check is at fault. Its two tests: the worst error falls 0.1095, 0.0332, 0.0109,
  0.0017 at h = 0.001, 0.01, 0.03, 0.1 on full.s1's *starting* weights (`origin_gradcheck_steps_full_s1.txt` lines 1
  to 4); and a directional check on all twelve models has largest relative error 1.53e-3, at full_wide.s1
  (`origin_gradcheck_direction.txt` lines 8 to 19). "G1, read as what it was written to test, holds" is the results'
  reading (`ORIGIN1_RESULTS.md` lines 26 to 28). The frozen VOID stands beside it. Any plan that cites ORIGIN-1's
  values cites a run that is VOID as frozen. [tree]
- G2 1.6569 and 1.6509 (`origin_result.json` lines 96 to 99). G3 plant 0.9853 and null p95 0.0631 (lines 90 and 91).
  G4 starts' mean 0.0011 (line 11). [measured, ORIGIN-1 run]
- Lines: L1, L2, L3, L5, L6, L7 and L9 are true; L4 and L8 are false (lines 125 to 135). Credits: w_channel noise,
  w_channel_b0 noise, w_resid init, a_dim init, a_top init (lines 2 to 8). [measured, ORIGIN-1 run, VOID as frozen]
- w_channel: init 0.0011, full 0.7377, gain 0.7366, spread 0.2615 (the noise pair 0.3925 and 0.6539). Gains by rung:
  noise 0.522, unigram 0.287, byteshuf 0.471, wordshuf 0.631 (lines 10 to 23). Per model: full.s1 0.7137, full.s2
  0.7618, full_wide 0.7408 and 0.7274 (`origin_raw.json` "models"). The 12 starts read −0.0206 to 0.0203.
  [measured, ORIGIN-1 run, VOID as frozen]
- Agreement (CKA): full–full 0.8933; mean full against init 0.2085, noise 0.0192, unigram 0.0036, byteshuf 0.0324,
  wordshuf 0.6725 (`origin_result.json` lines 81 to 88). Within a pair: full_wide 0.819, wordshuf 0.9886, byteshuf
  0.5879, unigram 0.3216, noise 0.2194. Full against the published GoldWorm: 0.5258 and 0.5344 (`origin_raw.json`
  "cka", from line 515). [measured, ORIGIN-1 run, VOID as frozen]
- Reference, the published GoldWorm: w_channel 0.6450, w_resid 0.6777, a_dim 66.19, a_top 0.0577, 1.1020 bpb on the 400
  windows (`origin_result.json` lines 100 to 118). [measured, ORIGIN-1 run]
- Each model took 3,721 to 5,256 s (`origin_raw.json`, `seconds`). The weight files (`*.npz`) are not in the tree,
  so no F2 model can be put in ORIGIN-1's CKA matrix. [tree]

**The two measures, exactly as `origin_measure.py` computes them** [tree]
- `w_channel` (lines 35 to 38, 41 to 46). The weights are stored flat (`origin_train.py` lines 35 and 137). For block
  l: fc = |mlp.fc| reshaped (768, 192), pr = |mlp.proj| reshaped (192, 768). in_share = fc.sum(1)/fc.sum(), out_share
  = pr.sum(0)/pr.sum(), and channel(l) is the Pearson correlation over the 768 hidden units. `w_channel` is the mean
  over the 6 blocks; `w_channel_b0` is block 0. `w_resid` (lines 43 to 45) correlates, over the 192 dimensions,
  written mass (rows of |attn.proj| + |mlp.proj|) against read mass (columns of |qkv · ln1.w| + |fc · ln2.w|), summed
  over the blocks.
- Null (lines 105 to 111). 200 draws. Each picks a random block and applies `rng.permutation` to fc and to proj. The
  arrays are 1-D, so **every element of each matrix is shuffled**, not just its rows. The statistic is |channel| and
  the p95 is reported. The null runs on the first `.init.npz` in sorted order. Plant (lines 112 to 116): in every
  block, 76 hidden units (FF//10) get fc rows × 3 and proj columns × 3, applied to that same start.
- CKA (lines 49 to 63, 69 to 72, 100 to 101). The windows are 400 starts `default_rng(20261208).choice(len − 130,
  400, replace=False)`, 129 bytes each. The state is `states[11]` (STEP12, after the 12th write, of NS = 13) at
  positions 63 and 127, which gives X of 800 × 192. Linear CKA = ‖AᵀB‖²_F / (‖AᵀA‖_F ‖BᵀB‖_F), with A and B
  column-centred, over every pair of all models, starts and GoldWorm. a_dim is the participation ratio of X's
  covariance and a_top is its top share. bpb is the mean over windows of mean nats over 128 positions, divided by ln 2
  (line 54).

## 2. READ-1's keys, and what was and was not composed

- The maps (`PREREG_READ1.md` lines 112 to 118; `read1.py` lines 198 to 201 and 356 to 373) map site a to site b
  inside GoldWorm v6, at the last position, fitted on the pooled FIT states. There are four forms: identity, shift,
  turn z = μ_b + s R (x − μ_a), and ridge-linear (λ = 1e-3 of the mean eigenvalue). R = U Vᵀ from the SVD of
  Z_bᵀ Z_a, with **the determinant left free**. `haar` fixes signs (lines 204 to 206); `procrustes` does not. s = ‖Z_b‖/‖Z_a‖.
  Controls: 10 Haar rotations and 10 rotations fitted on shuffled pairs. All 132 ordered pairs of sites 1 to 12. [tree]
- The staked T1 to T3 ran on a defective measure: "T1, T2 and T3 stand as scored above. They say little"
  (`READ1_RESULTS.md` lines 194 to 195). [measured, READ-1 run, GoldWorm v6]
- Post hoc, not staked (`read1_posthoc.json`, `took_donor_answer.median_over_contrasts`). Among sites 9 to 12, the
  turn beats all 20 controls in 12 of 12 ordered pairs. I recomputed this from the JSON. Over all 132 pairs, the share
  where the turn beats every control is 0.235 (`share_of_pairs_where_the_turn_beats_every_control`). The results label
  it **open** (`READ1_RESULTS.md` lines 218 to 220). [open]
- **Not composed.** RATCHET has no code that chains two keys and compares the chain with a direct fit (grep over
  `experiments/kindscope`: the one match, `explore_parallax2.py` line 1, is "decompose"). No code in either tree
  composes keys *across models*. In CIRISHolon, keys are composed along position inside one model: `compose`
  (`engine/kernel/reason/reader_a/fit.mjs` line 2945; SHEET.md E.8 at line 1535; rule CHAIN at lines 2019 to 2059,
  C_t = R_(t+14) ⋯ R_t against the lag-15 fit, answers GATE-RED, CHAIN-HOLDS, UNRESOLVED, VOID, CHAIN-BREAKS at
  line 2056). [tree]

## 3. The milestone and the beat

- `study/milestones/REASONING_TIER.md` is a DRAFT of 2026-12-22 (line 3). The ruling, word for word (lines 30 and
  31): "**The research lead's correction** (2026-12-22): the beat is not the walk directly; it is the remainder at
  level 4 or 5." Line 33 adds: "*This reading is the session's and is the lead's to confirm.*" Lines 38 and 39:
  "KEY-BEAT-1 as posed is therefore not a task of this milestone." Line 24 says KEY-BEAT-1 "reads the beat as
  something the walk passes straight up to a model." [tree]
- CLAUDE.md lines 552 to 555: "**The walk's beat is not passed up to a model as a period** (Eric, 2026-12-22: it is
  the remainder at level 4 or 5): KEY-BEAT-1, which looks for a literal 15-step period in GoldWorm's states, is not a
  task of the milestone. The milestone is met by an answer to the remainder read whichever answer it is." The words
  "not passed up to a model as a period" are CLAUDE.md's. They are not the milestone file's. [tree]
- Lines of issue 45 it bears on: row 4 (line 81, the turned law at periods 1, 3 and 15); the claim's third clause
  (line 87, "that chart's law is the fifteen steps"); the line on what stands against the claim (line 89, "no period
  3 or 15 along the text"); and line 6 (follows #43). Rows 1 to 3 and 5 to 8 ask for no period. [tree]
- Where the two meet. F2's arm (a) builds the turn into its shape (`beat.rs` `Shape::of`, lines 130 to 157, with
  `turn_after` at k % 5 == 4). That matches the milestone's "its law is declared" (line 111). A row-4 read over
  depth reads that built-in turn. Along position, nothing is imposed. No RT task names F2 or issue 45
  (`study/questions.json`, group RT). So a stake block's `task:` names "issue #45, row N". [tree] The ruling is the
  lead's: a plan states both, and does not settle them.
- Holon's bar adds a condition that issue 45's F2 line does not have. REASON.md line 300: "at a third of (b)'s write
  weights; and at M4a the beat is the law on (a)'s weights". [tree]

## 4. Misfits that bind a read of a model (`experiments/kindscope/MISFITS.md`, 34 lines, 30 rows) [tree]

| id | line | the registry's rule |
|---|---|---|
| KS-DIRECT-ONLY | 5 | every causal or attribution claim about a non-final block is measured through the full downstream network |
| M-PLANT-OBS | 6 | every stake runs a plant on its own state and site first; a plant that does not fire VOIDs the stake |
| M-JOINT-PASS-REGION | 7 | the plant must pass the WHOLE conjunction the stake reads |
| M-BASE-RATE-OMITTED | 8 | every accuracy record carries the majority-class rate and a permutation null beside it |
| M-TAG-AS-PROPERTY | 9 | every probe carries the type-consistent random-label control task |
| M-FLOOR-UNSTAKED | 12 | every difference a clause reads has an identity-intervention floor on the same instrument |
| M-ONE-MODEL-DELTA | 13 | a pass is reported as "beyond the declared surface baseline", naming it |
| H-POWER | 14 | a null at the real sample size must return the OTHER outcome |
| H-PLANT-BY-CONSTRUCTION | 15 | the plant's carrier is generated one state below the read and passes through the model to it |
| G-REBUILT-AFTER-REMOVAL | 17 | a removal verb measures re-emergence downstream and admits removals in order, not marginally |
| G-SECOND-READ | 21 | reads per split are counted; a test set read twice is not a test |
| KS-PRICE-NOT-COST | 30 | a carried/dropped verdict about what the MODEL uses needs the realised intervention beside the price |
| KS-PARTIAL-WORSE-THAN-COLLAPSE | 31 | a truncation plant is checked on the carrier at every rank, never assumed monotone |
| KS-NULL-EXPECTATION | 33 | a null's expected value is derived arithmetically (or simulated) before it is staked |

The three relational rows (M-LONE-READ-FOR-A-JOINT, M-READER-LEFT-OUT, M-JOINT-NOT-MEASURED) are not in kindscope's
registry. They are CIRISHolon's `conformance/gravity/MISFITS.md` lines 96 to 98. Their review text is RATCHET's
`study/workflows/study-forward.js` lines 248 to 250. [tree]

## 5. The eight rows: instrument, control, what is missing

Common to every row, and not in either tree: F2's weights for any seed; the exploring pair
(`/home/user/runs/explore/` is empty on 2026-12-24); the exporter `f2r` and its files (`win.u8`, `logp.f32`,
`stage_00..15.f32`); and SHEET.md's amendment for 16 stages and 128 positions. SHEET.md §2 (lines 158 to 175)
specifies 13 stages, 256 positions and N = 4,096 windows of TinyStories-valid. REASON.md lines 357 to 362 list both
as to be built first. CIRISHolon `2b5ac797` adds `Net::stream(k)` and `Net::probs()` (`beat.rs` lines 544 to 551).
These are the accessors any exporter reads. The scout's notes date from before this commit. F2 does not save its
starting weights (`examples/f2.rs` line 54 saves the end only). The start can be drawn again with
`Net::new(arm, SplitMix64(stream_seed(seed, "init")))` (line 34). [tree]

| row | instrument today: RATCHET | instrument today: CIRISHolon | control on record | missing |
|---|---|---|---|---|
| 1 carries what the text does not (issue l.78) | not in the tree | M1a: REASON.md l.273; SHEET.md §7.1 l.564 and §7.3 l.630; reader_a and reader_b. V6 shape only (13 stages, 256 positions) | DS, the drawn control (SHEET.md l.202 to 206); 200 random charts (REASON.md l.273). On F2: (b) in DS's place for M4a only (REASON.md l.361) | the 16-stage amendment; F2 stage files; an untrained F2 control of the same shape. The values 0.57 and 0.025 appear in issue l.78 and in no record file |
| 2 is it used (l.79) | kindscope's removal operations, v6 shape only (`wasm/native.py` l.8, OP_PROJECT_OUT) | M2: SHEET.md §7.4 l.638 to 656; the reference's `remove`, one stage, the forward runs on. V6 dense lane only | 200 matched random charts (REASON.md l.274) | a removal on F2's `Net`: it has no intervention entry (`pub fn` list, beat.rs) |
| 3 holds a chain (l.80) | not in the tree (READ-1 fits single maps) | `compose` and rule CHAIN, along position inside one model (§2 above) | the untrained model; reversed composition on the carrier (SHEET.md l.2051 to 2053) | the cross-model chain of the issue; F2 runs T = 128 positions, while CHAIN reads t up to 240 |
| 4 the beat as the law (l.81) | not in the tree | M4a: REASON.md l.277; SHEET.md §5.4 l.465 and §7.6 l.674 | (b)'s weights in DS's place (REASON.md l.361); 200 shuffles of the frames' order (l.277) | the amendment; a choice between depth and position; a bound on ‖R³ − I‖ derived before the run |
| 5 far context (l.82) | nearest: `torque_names.py` (name recurrence, EXPLORATORY, GoldWorm v6, torch; TORQUE_NOTES.md l.20) and `harvest.py` (EXPLORATORY); no bits split | SHEET.md §3.4 l.270 classes positions inside words, for state directions; D1's byte classes (REASON.md, 6.2 table) | the same split on (b) (issue l.82) | the split script on `logp.f32`; a definition of "second mention" |
| 6 generalise or memorise (l.83) | the training curve every 25 steps (`origin_train.py` l.172 to 174); held-out bpb (`origin_measure.py` l.54); no gap at fixed weights | f2.rs prints training bits per step (l.40); `train::score` (train.rs l.270 to 277) | (b); a dictionary arm (D1, owed: REASON.md 6.2) | the `train:SEED` window rule; the gap at fixed weights. Training text (valid) and held-out text (train file, 80M to 82M) are different files |
| 7 same structure across seeds (l.84) | `origin_measure.py` `channel`, `cka`, v6 shape through `native.py` | `beat.rs` `tensors` l.205 to 237: fc is FF × D and proj is D × FF, the layout `channel` reshapes | ORIGIN-1's values, VOID as frozen (§1) | a reader of HRT1 files and F2 stage files; the FF sets: (a) sets 1 and 3, (b) sets 1, 3, 6, 8, 11, 13 (`FRAME` with k % 5); the stage chosen of 16 |
| 8 calibration (l.85) | not in the tree. CAL-1 and CAL-G are port checks (CAL1_RESULTS.md l.1, CALG_RESULTS.md l.1). The Brier scores are of the plans' odds (FOLD2_RESULTS.md l.79, FOLD2B_RESULTS.md l.69) | not in the tree | (b) (issue l.85) | the bins and outcome set; a null of the model's own samples |

Every F2 result will carry *measured* with its domain: arm, seeds, 1,500 steps of ORIGIN-1's recipe,
holon-reason-train at a named commit, the machine and the windows. The plain v6 arm's seed 1 at 1.6610 and arms (a)
1.6291 and (b) 1.6760 appear in issue l.25 and REASON.md l.308 to 310 only. No log or weight file in either tree
holds them. [tree]

## 6. Study's stores

`node tools/evidence/graph.mjs --no-write --tree . --task RT4` printed, and the same holds for RT5, RT6 and Q1:
"TASK RT4: 0 statements tied: 0 the forward plan's own records, 0 older statements it or others tie by a use; 0
uses." It also printed no steelman claim, 0 theorems tied, 0 statements with a run, 0 links, and "no forward
experiment names this task in its uses". `study/forward/beat.quality/` holds no `records/`. [measured, the tool at
RATCHET 0537e334 on this shallow clone; no history-based check was run]

## 7. Looked at before any plan of this side

From `/home/user/briefs/CONTEXT_RATCHET.md`, "The models and what has been looked at":
- F2 seed 1 on the lead's first machine: (a) 1.6291 and (b) 1.6760 (issue l.25; REASON.md l.308 to 310). Seed 1 of
  (a) and (b) is being retrained on this machine, and its two scores will be read (REASON.md l.348).
- The exploring pair: seed 9 of (a) and (b). Instruments are built and gated on it, and what they print goes in the
  plan as looked at before the freeze (REASON.md l.343 to 344). The weight files do not exist yet.
- Seeds 1 to 5: read for their scores only until the lead freezes RATCHET's plan (REASON.md l.344, 357 to 358).
- ORIGIN-1's seed-9 exploration (PREREG_ORIGIN1.md l.56 to 61) and every number in §1 above.

## 8. Where the scout's notes were wrong

1. ORIGIN-1's G1 count: the notes (line 45) carry "7 of 12 read 0.011-0.042" from the results prose. The artifact
   gives 9 of 12 at 0.0105 to 0.0416 (`origin_raw.json`).
2. The null (notes line 93): "row-permuted (rng.permutation on axis 0 of the flat array as stored)". The arrays are
   1-D, so the permutation shuffles every element (`origin_train.py` l.35, `origin_measure.py` l.110).
3. F2 states (notes lines 122 to 124): "`Net.xs` ... is private; no public accessor". `Net::stream` and `Net::probs`
   exist at CIRISHolon `2b5ac797` (`beat.rs` l.544 to 551). The notes read `6eb8df14`, three commits earlier.
4. Seed-1 scores (notes lines 111 to 112): "not in any file of the tree". They are in RATCHET_45.md l.25 (commit
   0537e334) and REASON.md l.308 to 310. They are still in no log or weight file.
5. Issue line numbers (notes lines 204 to 206, 285): l.2, 74, 77, 83 and 85 are the scratch body's. The tree copy
   has l.6, 78, 81, 87 and 89.
6. The start weights (notes lines 112 to 113): "cannot be formed for F2 without a change". They are not saved, but
   they can be drawn again from `stream_seed(seed, "init")` (f2.rs l.34). Saving them is a writer; it needs no
   change to the trainer.
7. The beat ruling (notes line 193): the notes quote it as the milestone's words. "Not passed up to a model as a
   period" is CLAUDE.md l.553. The milestone's own words are lines 30 to 31 and 38 to 39 (§3), and line 33 marks its
   reading as the session's, for the lead to confirm.
8. The misfits (notes lines 251 to 255) leave out rows that bind these reads: KS-DIRECT-ONLY (5), M-FLOOR-UNSTAKED
   (12), G-SECOND-READ (21), KS-PRICE-NOT-COST (30), KS-PARTIAL-WORSE-THAN-COLLAPSE (31), KS-NULL-EXPECTATION (33).
9. READ-1 post hoc (notes lines 155 to 156): "12 of 12" holds. The notes do not give the all-pairs share, 0.235.
