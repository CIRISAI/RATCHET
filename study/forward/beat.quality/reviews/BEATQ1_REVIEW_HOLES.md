# BEATQ-1, review at step 4 (Attack): holes in the design

Plan: experiments/kindscope/PREREG_BEATQ1.md at 276edfd6d121dc0a5f94b6d72b366c98d9fd81d1. Read whole, with issue 45's
section (study/forward/beat.quality/issues/RATCHET_45.md lines 72 to 89), PROCESS.md, the context file, CIRISHolon's
beat.rs (fn tensors, forward, stream) and examples/f2.rs, and origin_measure.py's cka. One pass. The plan was not edited.

What I ran: `check_stake.py` prints "serves yes" and "rules yes 6 rules with 24 answers", exit 0.
`prereview_check.py` passes, with notes only. I checked three numbers. P(|t| > 2) at 4 degrees reads 0.1155 in a
400,000-draw simulation, against the plan's 0.1161. P(X <= 14) for Binomial(20, 0.95) is 0.00033, against the plan's
0.0003. Arm (b)'s 3,201,024 numbers come out only with a 256 x 192 wpe, which agrees with section 3.3's account of the
two starts. The beat.rs forward pass agrees with the plan on three points: the read-out uses the tied byte table, the
three turns at stage 15 compose to the identity, and every group is scaled by the same product of the three scales.

## The stake block against PROCESS.md section 5, line by line

- `task:` present. It names an issue's rows, which section 5 allows, and no RT task (the plan flags this, section 9
  item 1). Holds.
- `experiment:` `kindscope.beatq1`. Holds.
- `status: DRAFT`, `frozen at: not frozen`. Holds.
- `rule.NAME.answers:` six rules, four answers each, all in capitals. Holds. Exactly one answer can come true provided
  VOID takes precedence over the t-branches. Line 48 says that, but the rule texts in section 3 do not repeat it
  (a nit, not a hole).
- `expected:` one answer per rule. Holds.
- `chance.*:` all 24 are present, and each rule's chances sum to 1.00. Holds.
- `runs:` holds.
- `rerun:` it re-runs the instrument alone, from `/home/user/runs/beatq1`, a path outside the repository. The 44
  exports the numbers come from cannot be made again from this line. See hole 10.

## Holes

1. **FAR's quantity confounds which names recur with use of the earlier mention.** Section 3.1, lines 247 to 252.
   `F_X` compares the mean bits of first-mention letters with second-mention letters, matched by position bin and
   nothing else. The two sets do not hold the same names. Second mentions are dominated by a story's protagonist
   names (Lily alone is 3,021 of 15,942 occurrences, line 124). First mentions carry more of the rare names that
   occur once. A model with a better prior on common names saves at second mentions without using the earlier
   mention at all. Arm (b) has three times the numbers of arm (a), so the two arms can differ in that prior. Then
   `d_s` reads a difference in name prior, not in far context. The name-weighted `F` and `F` without Lily (line 272)
   are only printed. **Fix:** stake a within-name, within-bin difference: for each (name, bin) cell holding both
   first- and second-mention letters, take b1 − b2 and weight the cells by their second-mention letters. Print the
   present `F` beside it. Add a plant to R5c in which first and second mentions carry different names at equal cost.
   The matched form must read 0 and the present form must not. **Blocks the freeze.**

2. **CAL compares raw ECE, but ECE's finite-sample floor `E0` depends on each model's sharpness.** Section 3.5, lines
   369 to 381 and 383 to 390. Each bin's `|Σ(P − Y)|` has a positive expectation even for a perfectly calibrated
   model. The plan derives that expectation itself as `E0`, which is a function of the model's distribution. A rough
   size at 51,200 positions is up to about 0.0016 a bin, summed over 20 bins. That is the same order as the ECE of a
   small LM. The arms differ in bits (1.63 against 1.68 on seed 1), so their `E0` differ systematically. The
   difference repeats in every seed, so it is not noise, and five seeds can carry it past `t = 2`. CAL then reads a
   difference in the floor and calls it calibration. **Fix:** stake `ECE_X − E0_X`, or `ECE_X` minus the null's
   simulated mean, and keep raw ECE as a print. Add a rule-step plant: two calibrated made models of different
   sharpness must read CAL-LEVEL. **Blocks the freeze.**

3. **CHANNEL measures channel strength, but issue 45's row 7 asks whether the structure is the same across seeds.**
   Section 1 table line 135; section 3.4. The issue's question is "Is it the same structure across seeds?", read with
   "the w-channel ... between seeds of (a), against between seeds of (b)" (issue line 84). `c_a(s) − c_b(s)` asks
   whether (a) makes stronger channels. That is a different question, and it carries no between-seed comparison.
   Section 9 puts AGREE's reinterpretation of the issue to the lead (item 3) but not this one. **Fix:** choose one of
   two. (i) Stake a between-seed quantity for the channel, for example each arm's seed-to-seed spread of `c`, or the
   agreement of the sorted in/out share profiles across seeds, which is permutation-free over hidden units. (ii) Keep
   CHANNEL, rename it to what it reads ("stronger channels"), and add an item to section 9 saying it departs from the
   issue's words, for the lead to rule before the freeze. **Blocks the freeze** (the thing measured is not the thing
   named, and that is not disclosed).

4. **The rule step (pairing, the sign of `d_s`, `t`, the answer) is guarded by no gate in section 6.** S1 checks
   per-model numbers only (lines 448, 476 to 477). C4 feeds identical files to both arms, so `d_s = 0` whatever the
   sign convention. CAL's `d_s` is reversed (`ECE_b − ECE_a`, line 379). A sign or pairing slip there, or in AGREE's
   jackknife, would invert an answer and nothing in section 6 would turn red. Section 10's made five-seed sets would
   catch it, but they sit in the prereview arithmetic: they are not gates, have no VOID mapping, and are not listed
   as run before the read. **Fix:** add a gate G-RULE to section 6 that runs every P-* plant of section 10 through the
   instrument's own rule code before any read, with its own planted fault (for example CAL's sign flipped), and
   serves every rule. Does not block the freeze on its own: section 10 shows the intent. It must be in section 6
   before the run.

5. **The plant for R7d (starts near zero) convicts only if the trained channel is above 0.1, and nobody has read
   that.** Section 6, line 443. The plant "the trained weights offered as the starts" goes red only when a trained
   model's channel lies outside ±0.1. F2's trained channels are unread: ORIGIN-1's 0.71 is v6's, and (a)'s sets are
   shared three ways. If seed 9's trained channel comes out near zero, the plant is not convicted and, by line 425,
   the run does not start. The gate's pass then depends on the exploring read, not on the design. **Fix:** plant the
   R7c channel (76 units × 3) into the offered "starts". That reads about 0.985 by construction. Not blocking.

6. **The target-only files of the stride, T and H rules are never checked against their windows.** Sections 2 and 6.
   C3 ties target-only to the full logp on `score400` alone (line 431). C2 covers full files only. C1 checks
   `win.u8` against the text, not that the log-probabilities were computed on those windows. FAR (15,503 windows)
   and MEM (16,000 windows a seed) rest wholly on target-only files from rules that no gate ties to their logp. An
   exporter slip specific to a rule, such as a window index off by one between `win.u8` and the forward pass, passes
   every gate. S1 reads the same files and cannot see it. **Fix:** for each rule, export full logp for its first 64
   windows and apply C2 and the C3 bit-for-bit target check to them. Alternatively, let the instrument recompute
   those windows' target logp from the HRT1 weights, as R7f does, within a derived tolerance. Not blocking, but it
   belongs before the run.

7. **That a regenerated start is the trainer's real start is assumed, not gated.** Section 2, lines 153 to 154 and
   536. AGREE's `A0`, `B0`, CHANNEL's starts and R7d use starts "drawn again" from the seed's init stream. C1 checks
   only that the manifest's sha256 matches the file it names. **Fix:** have the trainer write the step-0 HRT1 file
   for seed 9 and require a sha256 match with the regenerated start, or match the trainer's step-0 printed loss.
   State it as a gate with a planted fault (a start drawn from the wrong key). Not blocking.

8. **AGREE's state set stacks two positions, so CKA can read the 63 / 127 split.** Section 3.3, line 312. Column
   centring is over all 800 rows. Any mean difference between the states at positions 63 and 127 becomes a direction
   every model shares, and both arms add position (a: 64 shared columns; b: 192). The gain `G` subtracts the starts,
   but training can strengthen the position split differently in the two arms. Then `G` reads the position clock,
   which is the confound issue 45 line 89 already names for the chart. **Fix:** print, beside the staked form, CKA
   with each position's states centred within their own position (and each position alone). Better, stake that form
   and keep ORIGIN-1's form as the print. Not blocking if printed. Say it in section 9 if the ORIGIN-1 form stays
   staked.

9. **C4's plant breaks FAR alone, yet C4 serves every paired rule.** Section 6, line 432. "One arm's class map taken
   at index j + 1" exists only in FAR. For MEM, AGREE, CHANNEL and CAL the identity gate has no plant that shows it
   can go red. **Fix:** one asymmetric plant for each paired rule (for example, MEM reading H from the (b) slot's
   seed list, CHANNEL skipping one set in arm (b)'s slot), or say that C4's job for those rules is done by G-RULE
   (hole 4). Not blocking.

10. **The files the numbers come from are kept outside the repository, and `rerun:` cannot rebuild them.** Stake
    block line 44; section 9 lines 504 to 514. PROCESS.md section 4 says: "Keep the files a report's numbers come
    from in the repository". The 3.3 GB of exports at /home/user/runs/beatq1 cannot be kept there whole. **Fix:**
    name what is kept: every `manifest.json` (with sha256 of every file and the exporter commit), `starts.u64`, the
    per-model numbers JSON from both instruments, and the reads log. Make `rerun:` or a second line give the 44
    exporter commands. Not blocking.

11. **Section 5 uses labels that are not among the four.** Lines 416 to 417 label `p/(n+p)`, `E0` and the simulated
    rates "derived" and "simulations". PROCESS.md section 2 allows only proved, measured, open or wager. **Fix:**
    `p/(n+p)` and `E0` are approximations under stated laws, so label each claim's use: the simulated rates are
    measured on a made noise model (name it), and the approximations are wagers about the real states until R7b and
    R8c read them. Not blocking.

12. **The step-2 reading the plan stands on is not on the plan's branch.** Line 5 cites
    study/forward/beat.quality/READ.md at c45fbe00. That commit is on `claude/beat-quality-45`, not on `plan/beatq1`,
    and the plan's tree does not hold READ.md. The 9-of-12 G1 count and the null's construction (lines 70, 80) rest
    on it. **Fix:** bring READ.md onto the plan's branch before the freeze, or cite it by blob hash. Not blocking.

13. **What the arms differ in is three things, and the plan does not say which one an answer can be laid to.**
    Section 2, lines 156 to 159. (a) differs from (b) in sharing, the turn and the group scales, and has a third of
    the numbers. Every rule, MEM most of all (capacity to memorise), can be moved by the count of numbers alone.
    M-ONE-MODEL-DELTA's wording ("(a) beyond arm (b)") is kept. The section on what is not claimed should add one
    line: no answer is laid to the turn, the sharing or the count of numbers separately, and arm (e) is the run that
    separates them. Not blocking.

## What is missing

- A within-name form of FAR (hole 1).
- A floor-corrected CAL (hole 2).
- A between-seed reading of the channel, or a section 9 item for the lead (hole 3).
- A rule-step gate in section 6 (hole 4).
- Logp-to-window checks on the stride, T and H rules (hole 6).
- A check that the regenerated starts are the real starts (hole 7).
- A position-separated CKA print (hole 8).
- The list of files kept in the repository (hole 10).
- READ.md on the plan's branch (hole 12).

## Verdict

Fix first. Holes 1, 2 and 3 block the freeze. Two of them are confounds inside staked rules (FAR and CAL), and the
third is a rule that measures a quantity other than the one issue 45's row names, without saying so. None of the three
needs a redraft: each has a local fix, and the rest of the design holds as checked above (the gates mostly convict
their plants, the arithmetic checks, and the relational rows are answered). Holes 4 to 13 belong in the same mend.
