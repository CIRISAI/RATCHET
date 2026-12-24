# BEATQ-3 review: holes in the design (PROCESS.md step 4, Attack)

Plan read: `experiments/kindscope/PREREG_BEATQ3.md` at commit 58c6920c0a74b42ef286ead445ac536e5586be24, whole. Read beside
it: `PREREG_BEATQ1.md` (same tree), `study/forward/beat.quality/issues/RATCHET_45.md`, CIRISHolon's
`engine/kernel/briefs/REASON.md` parts 4.2, 6.2 and 6.3 (branch claude/reason-tier-537, head 01307a278), RATCHET's
`PROCESS.md`. One pass. The plan was not edited.

Tools run on the plan, from the worktree root:
- `check_stake.py`: "serves yes", "rules yes 8 rules with 32 answers". Every rule's chances sum to 1.00.
- `Audit/prereview_check.py`: PASSED.

The stake block against PROCESS.md section 5, line by line: `task:` present; `experiment:` present; `status: DRAFT`;
eight `rule.NAME.answers:` lines, each with four answers in capitals; `expected:` names one answer for each rule;
a `chance.` line for every one of the 32 answers, each rule summing to 1.00; `runs:` present; `rerun:` present;
`frozen at: not frozen`. The block conforms. Two notes on its content, not its form, are holes 2 and 12 below.

## The confound, answered first

The lens asks which difference each rule reads. K differs from arm (a) in three ways at once: numbers held (20,296
against 1,100,035), memory (a linear chart of 30 numbers stepped through 128 to 1,920 sub-steps against attention over
the whole window), and training (a learning rate chosen among four by KD's sweep, against arm (a)'s 3e-3; holes 2 and
5). F differs from arm (a) in its read schedule (a byte a frame) and, at 1,500 steps, in its training bytes (three times
arm (a)'s). No rule of the eight separates any of these. The plan says so for K (section 2, lines 243 to 246: "an
answer says where K's bits are lost, not why"), and that scoping is honest. What follows is where the scoping fails
inside the plan's own words, and where a cheap ablation would let a rule say more.

## The holes

**1. FMEM's held-out set is not held out for arm (f).** Section 3.6 lines 441 to 445 and gate R6a (line 519) keep an H
start when it lies at least 129 bytes from every drawn start. That is the span arm (a) trains on. Arm (f) at 1,500 steps
trains on 385 symbols from the start of each draw (section 3.6 line 452; REASON.md part 6.2, arm (f): "A training window
is 128 positions, 385 symbols and 384 predictions, from the start of (a)'s window of that draw"). An H window starting
129 to 384 bytes after a drawn start lies inside bytes arm (f) trained on. With 24,000 draws over 150,750 candidate
slots of 129 bytes, a large share of the kept H windows sit in that range. `b_F(H)` is lowered by training data, `M_F`
shrinks, and FMEM is pushed toward FMEM-LESS by construction. The thing measured is not the thing named.
*Fix:* for FMEM build H against the bytes each predictor trained on: keep a candidate when its 129 bytes overlap no
trained span `[s, s + 384]` of any draw (one H list for the pair, built against the wider span, so X and A read the same
H). Gate R6a checks the 385-byte span; its plant is H built at 129 for F (overlaps are found). Restate the count of H
windows kept. *Blocks the freeze.*

**2. The process K's recipe is stated wrongly and is not fully named.** Section 2 line 221 trains K "under ORIGIN-1's
recipe (1,500 steps ..., AdamW 3e-3, warm-up 100, cosine)". REASON.md part 6.3, line KD, chooses "the rate ... among
four rates the lane names before its sweep" and trains at 1,500 and at 6,000 steps. The plan names only `k`, the mode
and `n` for the mend to fill (lines 69 to 70, 222 to 225), so the rate and the step count of the five staked trainings
are left open, and gate C1 checks neither. Mode 1 is named as "`k` = 32 in mode 1" without `P`, where KD reads mode 1
"with one map". The label of section 5 (line 470) inherits the error.
*Fix:* the mend names K's full cell: `k`, mode, `P`, `n`, rate, step count, and that K's training starts every window
from `c0` (as its scoring does). C1 checks every one against the manifest. Correct line 221 and section 5. *Blocks the
freeze.*

**3. SPELLER and CARRIER name more than `t` reads.** KFAR (section 3.3, lines 373 to 376) reads only the sign of
`S_in − S_far`. KFAR-SPELLER is glossed "K ... keeps the spelling and drops the far context". A K with `S_in = 0.2` and
`S_far = −0.3` on every seed returns SPELLER, yet keeps a fifth of arm (a)'s spelling gain. Section 9 item 5 (lines 616
to 619) says outright that a K over the pair table gives shares under zero "which the rules read as they are": then
both shares are negative and SPELLER or CARRIER is returned for a predictor that keeps neither. The context file's
sentence the plan serves, "a fast predictor that spells and does not carry far context is read as that", needs the
spelling clause measured, not only the difference.
*Fix (either):* (a) add the level to the answer: SPELLER needs `t > 2` and `S_in(X_s) ≥ 1/2` on at least four seeds, and
a fifth answer, KFAR-NEITHER, when `t > 2` and that count fails (re-stake the chances); or (b) keep the rule and rename
the answers to what they read, KFAR-INSIDE-MORE / KFAR-FAR-MORE / KFAR-LEVEL, with the gloss "keeps a larger share of
arm (a)'s gain inside words than at a seen name", and stake a separate KIN/FIN count rule on `S_in ≥ 1/2` mirroring
KHALF. (b) keeps the family at a count rule, not another `t`. *Blocks the freeze.*

**4. The question line names a distance the quantity does not enforce.** Line 205: "a name read 20 to 127 bytes
back". `F` (section 3.1) takes every second mention whose earlier mention ends before it in the window, at any distance,
including under 20 bytes. Nothing in section 3.1 or 3.4 reads distance.
*Fix:* drop "20 to" from line 205, or print `F` (not staked) in distance bins of the gap between the earlier mention's
last letter and the second mention's first letter (1 to 19, 20 to 63, 64 to 127) for every predictor. The binned print
is the cheaper half of the ablation the lead asks for, since it shows where a short memory loses the name. *Does not
block.*

**5. No ablation separates memory from numbers from training.** The research lead's word of 2026-12-24 (context file,
last section): "each claim gets the run with the one thing removed". For row 5 the plain removal is memory with numbers
and training kept: arm (a) itself read with its attention limited to the last `L` bytes (an exporter rule CIRISHolon's
side can add: the context file lists "more rules are added on request"). `S_far(A_L)` at `L` = 16 tells the reader how
much of arm (a)'s gain at a seen name a short memory alone loses on these cells, beside K's and F's. Without it every
KFAR or KHALF answer stands as "K against arm (a)" with three differences in it.
*Fix:* add `A16` (arm (a), seed 9 and seeds 1 to 5, attention masked to the last 16 bytes, stride rule only) as a printed
reference with its shares, or, if the lead orders it, a staked count rule on it. State its cost (stride, 15,503 windows,
under arm (a)'s cost a window). *Does not block;* without it the results say "where", never "why", and the plan already
says so.

**6. FFAR and FHALF confound the read schedule with three times the training bytes.** F1500 is staked (section 2 line
231; section 9 item 3). It sees 3 × 3,072,000 symbols where arm (a) sees 3,072,000. A gain of F at a seen name over arm
(a), or a loss, mixes the frame read with the data. F500 (equal bytes) is printed, not staked.
*Fix:* say so in section 2 beside line 243 as it is said for K; print `S_far(F500) − S_far(F1500)` per seed so the reader
sees the bytes' part. The staking choice stays the lead's (item 3). *Does not block.*

**7. KMEM reads capacity and level, not memorisation.** `M = b(H) − b(T)` (section 3.6) in absolute bits. A predictor of
20,296 numbers that has gained little over the pair table has little to hold and a small gap whatever it does with what
it learned; the plan's own expected KMEM-LESS at 0.55 rests on that. Every window is seen once, so arm (a)'s gap is
small too, and the paired `t` on two small gaps reads mostly noise and level.
*Fix:* print beside `M` the relative gap `M_X / (b_P(H) − b_X(H))` (the share of the predictor's own gain over counting
that is lost off its training windows) with the same `t`; if the lead prefers, stake the relative form in place of the
absolute. *Does not block.*

**8. The order with BEATQ-1 is not fixed, and A's class split can be printed before this plan's freeze.** A's files are
BEATQ-1's (section 2 line 235; section 9 lines 582 to 583, "if BEATQ-1 runs first"), and A's calibration null is
BEATQ-1's (code 0, line 424). If BEATQ-1's staked read runs before BEATQ-3 is frozen, arm (a)'s class bits, `F_A`,
`D_far`, `Q_A` and `M_A` on seeds 1 to 5 are printed and could be read while BEATQ-3's bars and floor are still open to
the mend. G-SECOND-READ (line 530 and section 8) counts this plan's opens only.
*Fix:* state that BEATQ-3 is frozen before BEATQ-1's staked read, or that any BEATQ-1 number printed before BEATQ-3's
freeze is listed in BEATQ-3 as looked at; count reads of A's files across both plans in one log. *Does not block,* if
the order is stated.

**9. No gate checks K's log-probabilities are the kernel's.** C1 checks that the manifest names `kernel_rsn.wasm`'s
sha256; C3 checks the bits against the score the same host printed. Neither runs the module. A host that wrote the
trainer's own forward, or the Rust referee's, would pass both.
*Fix:* gate C3k: the instrument loads the manifest's tables into `kernel_rsn.wasm` (or the referee, whose pins equal the
module bit for bit, REASON.md part 4.2) and replays the first 64 windows of `score400`; every logp equals the export's
within the f32 rounding of C2. Plant: an export with one table entry changed after scoring. K reads 51,200 bytes in
about a second (section 9's table), so the gate costs nothing. *Does not block.*

**10. The gates of the exploring seed may not exist for K and F before the freeze.** Section 6 line 492 runs gates on
seed 9's K and F1500 files "where they exist". If F1500 seed 9 is not exported, C3, C3b, C5 and C7 meet arm (f)'s real
files first in the staked run, and a red gate there costs the rule after the freeze.
*Fix:* require seed-9 K and F1500 exports in every rule before the staked run, and list them in section 9's list of
what the plan needs from CIRISHolon's side; if F1500 seed 9 cannot be had, say the gates first read F in the staked run.
*Does not block.*

**11. VOID lists name a gate that does not exist and leave one implicit.** KFAR, KCAL and KMEM list "C1 to C7"; there is
no C6, and C3b sits inside the range by letter only. KHALF's list (line 394) is written out and omits C3b.
*Fix:* list every gate by id in each rule's VOID condition and in the "serves" column, the same set in both places.
*Does not block.*

**12. The shape of K is chosen on the scoring text.** Section 9 item 5 (lines 616 to 619): if KD names no shape under
the pair table, "the shape with the lowest bits on the scoring windows is still named". The scoring windows are the text
rows 5 and 8 read. It is seed 9, not seeds 1 to 5, so it is not a second read of the test seeds; it is a choice made on
the test text. KD's own rate sweep uses held-out windows of the training text.
*Fix:* choose K's shape, in every case, by bits on windows of TinyStories-valid that seed 9's training did not draw (as
KD chooses its rate). *Does not block.*

**13. The named fast predictor set is short of the goal's.** The context file's last section points the judging at K
"alone and with the model's chart handed over every 255, 15, 5 and 1 bytes", and at arm (f). The framed process is
named and set aside (section 9, lines 632 to 638) with what a later plan needs. That is stated, not hidden, and reading it
on seeds 1 to 5 needs arm (a)'s stage files, which stay closed until the freeze.
*Fix:* none required in this plan beyond what it says; print `F` and the shares for the framed process on seed 9 (the
exploring pair, where it exists) as description, so the pursuit table of REASON.md part 6.3 has a quality read beside
`S(H)`. *Does not block.*

## Checked and found to hold

- Exactly one answer per rule: the VOID-first order and the `t` / `SE = 0` / count partitions of sections 2 and 3.4 leave
  no outcome without an answer and no two answers true together.
- Every answer is reachable: the carried plants R5d, R6c, R8d and the made sets D1, D2, D5 drive each rule to each side
  and to LEVEL on real or made files; D3 covers `SE = 0`; G-RULE covers NaN and infinity.
- Each plant convicts by an error in what its gate breaks (C4, D1, D2, D4, D5, R5a, R5c, R6b, R6c, R8b, R8d, G-RULE were
  each worked through: the faulty instrument returns a different answer or number from the correct one).
- The arithmetic of D1 (`t = 50.9`), D2 (`t = −14.14` on the raw share, 0 on `F`), the binomial 6/32 and 20/32, the
  family figure 0.52 and R8a's 0.0003 recompute.
- C4 cannot pass vacuously: its plant moves `S_far(A)` off 1.

## Verdict

**Fix first.** Holes 1, 2 and 3 block the freeze: FMEM reads a held-out set arm (f) trained on, K's training cell is
misstated and unnamed beyond its shape, and KFAR's answers name a spelling level the rule does not read. Each has a fix
that changes no bar set from a reading. Holes 4 to 13 are fixes of text, prints and gates that the mend should take in
the same pass.
