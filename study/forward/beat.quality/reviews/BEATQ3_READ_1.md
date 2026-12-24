# BEATQ-3: independent read 1 of the mend

Read: `experiments/kindscope/PREREG_BEATQ3.md` at commit 03d31dade738f0f14918ca59d1089cca6c2cf693, whole;
`drafts/PREREG_BEATQ3.draft1.md` (the stake block and opening); the three reviews `BEATQ3_REVIEW_{HOLES,RELATIONAL,
BARS}.md`; the mend table. No earlier independent read of BEATQ-3 is on file. No model file and no file of
log-probabilities was opened. Scripts of this read ran on made numbers and on the scoring text alone, and are not kept.

**Verdict: fix first.** Six gates and printed quantities do not behave as the text says on a correct instrument (items
1 to 6), and the text is not yet the text to be frozen (item 7). No bar, no answer and no rule needs to change.

## Checks run

- `check_stake.py` (CIRIS_STUDY at the pin), exit 0: `serves yes`; `rules yes 10 rules with 42 answers`.
- `Audit/prereview_check.py`, exit 0: `PASSED`. It reads the D2 row as declared (0.0) and does not compute it; item 1
  shows the declared reading is not what the gate reads.
- Section 0's two scripts, extracted from the plan and run on the scoring text: the first has the stated sha256
  d9d0dedc...9228; they print 339 names, 1,077,623 / 355,348 / 61,614 / 489,799, 2,629 windows, 3,296 second mentions,
  844 / 1,546 / 906. The text's sha256 matches.
- D1's carrier: lambda 0.0292 to 0.0923, S_far(M) 0.0833 to 0.2309, mean -0.8415, SE 0.02609, t = -32.25. Holds.

## The holes of the three reviews

HOLES 1 to 13, RELATIONAL 1 to 13 and BARS 1 to 14 each have a change in the text that I found, except RELATIONAL 7,
kept with a reason (a gated rotated null voids a correct run with chance 0.1161). That reason holds, and item 3 shows
the mend gates the same thing elsewhere. RELATIONAL 6 is answered by a plant whose sign is not guaranteed (item 4).
BARS 12 is answered, and its new second pair is item 3. No answer was dropped (renames: SPELLER/CARRIER to INSIDE/FAR,
WORSE/BETTER to OVER/UNDER; NONE, KIN, FIN added), no bar moved, no rule weakened.

Exactly one answer: holds for all ten rules on the degenerate cases (all seeds equal, SE = 0, a refused or missing file,
NaN, infinity, D = 0 with se = 0, which passes the floor `D >= 4 se` and is then caught by the non-finite clause).

## What is open, each with its fix

1. **Gate D2 reads INSIDE on a correct instrument.** The text says `d_s = 0` on every seed and LEVEL "by the SE = 0
   branch". D2's files are target files, f32. With D2's own costs, X stored as f32 and the mixture formed in f64 from P
   and A, the five `d_s` are 4.8e-8, 2.7e-9, 5.6e-8, 8.9e-9, 7.8e-8: SE is not 0, m = 3.9e-8, **t = 2.70**, the rule
   step returns INSIDE (the same under `logaddexp`). The gate is red and KFAR and FFAR read VOID. *Fix:* D2 requires
   `|d_s| <= 1e-6` on every seed (derive the bound from the f32 rounding) in place of the word LEVEL, and the raw form's
   `t = 11.31` stays. Change the prereview row to match.
2. **Gate R5e requires LEVEL on rounding noise.** `|d_s| <= 1e-8` is sound; "LEVEL" is not implied by it, since `t` is a
   ratio of two rounding-size numbers. On made log-probabilities (gamma draws, f32 files, the rule's own bisection, 100
   trials) every `|d_s|` was under 2.3e-9 and `|t| > 2` in 22 of 100. *Fix:* R5e's criterion is `|d_s| <= 1e-8` alone;
   the planted fault (the largest lambda) still breaks it. Say the same wherever a gate asks LEVEL of differences that
   are zero only up to rounding, and state that the mixture at `lambda = 1` returns A's values bit for bit and at
   `lambda = 0` P's (R5d's "X equal to A, LEVEL" depends on it: `log(exp(a))` differs from `a` for 22 % of values, the
   same on all five seeds, so SE = 0 with m not 0 reads a side).
3. **Gate R8d's second pair voids a correct run by chance.** It draws outcomes for two calibrated predictors, five made
   seeds, and requires LEVEL. That is a true null with independent noise: `P(|t| > 2) = 0.1161`, the figure section 8
   gives as the reason not to gate the rotated null. It serves KCAL and FCAL. Also, "X equal to A, LEVEL" in R8d does not
   say which null seed the X slot takes; with another seed than A's the difference is null noise. *Fix:* state that X
   equal to A takes A's own draws (`d_s = 0` exactly); for the second pair require a derived bound on `|m|` (four
   standard errors of the null draws' noise, as R8c derives its own) in place of the word LEVEL, or print it.
4. **R5d on F1500's own file has no guaranteed sign.** The plant mixes arm (a)'s second-mention probabilities into the
   base. That lowers the base's second-mention bits only where arm (a) is better than the base by more than the mixing
   gain. F1500 trains on three times arm (a)'s bytes and is expected to keep most or all of arm (a)'s saving (FHALF-MOST,
   FIN-MOST expected); where it reads fewer bits than A at second mentions, the planted `d` has the other sign and the
   gate is red on a correct instrument. *Fix:* on K's and F1500's bases plant a saving from the base's own rows,
   `p' = (1 - w) p_base + w` on the target at second-mention rows (R6c's form), which always lowers b2 and raises
   `S_far`; keep the mixture-with-A form on the A base.
5. **Gate C1 is red on every correct swap export, and C1 voids all ten rules.** C1 requires, "for every rule but T",
   that `win.u8` equals the text's bytes at each start. `swap` windows hold replaced bytes by construction. *Fix:* for
   `swap`, C1 checks that `win.u8` equals the file RATCHET wrote (by sha256) and differs from the text only inside the
   replaced mentions; `starts.u64` equals A's.
6. **Three further gate or print texts cannot be run or do not read what they say.**
   a. C7 asks row 0's 256 log-probabilities "on the stride rule"; stride files are target-only past the first 64
      windows. *Fix:* "on score400 and on the first 64 stride windows (logp64)".
   b. C3b reads `win[p + 1 + o]`; at p = 127, o = +1 that is index 129 of a 129-byte window. *Fix:* p from 0 to 126.
   c. The swap replaces every mention that stands before a second mention of the same name, so a second mention that has
      a third is itself replaced: **368 of the 3,296** (11 %, counted on the scoring text). On those, `G` reads the cost
      of a random name, not the loss of the earlier mention. *Fix:* take `G` over second mentions that keep their own
      letters (the last mention of each name, or replace only the first mention and drop windows' third mentions from
      `G`), and state the draw order of `default_rng(20261224 + 96)` (windows in order, names by first appearance,
      candidates sorted), and whether one replacement serves all mentions of a name in a window.
7. **The text is not yet the one to freeze, and a second team cannot run it from it alone.**
   a. K's cell is not written into section 2 (the plan says it goes in before the freeze, from eight held-out scores not
      yet printed; `/home/user/runs/kd/` holds `runs.sh` alone at this read). The text says the plan does not go to
      freeze without it and points to section 9, which does not say so: add the sentence there.
   b. Arm (a)'s shape and recipe are not in the text (only "arm (a) at 1,500 steps"), and F is defined as a change to it.
      *Fix:* one paragraph: width 192, 15 writes from 5 sets, the turn, the parameter count, 1,500 steps of 16 windows of
      128 predictions, AdamW 3e-3, warm-up 100, cosine, the trainer's commit.
   c. The label shuffle of `F` gives no draw order and its 95th percentile no method, while S1 compares the two
      instruments within 1e-8 and that percentile is a VOID floor. *Fix:* state the order of names, mentions and draws,
      and `numpy.percentile(values, 95)`.

Smaller, for the same pass: the paragraph after the stake block says chances are carried "where an answer kept its
meaning"; KFAR-INSIDE and FFAR-INSIDE carry draft 1's SPELLER chances across a changed contrast (say so). R8f's "at
least 15 of 20" has no derived chance of a false red (R8a's has): derive it or state it as a wager. The floor of 12,000
windows in H has no stated reason.

## What I did not check

The exporters, trainers and CIRISHolon's KD code (read only through the reviews); no number that needs a model or a
table's per-class split; the power table's simulation (the BARS reviewer reproduced it).
