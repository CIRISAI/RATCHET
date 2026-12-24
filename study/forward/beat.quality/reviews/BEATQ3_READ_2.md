# BEATQ-3: independent read 2 of the mend

Read: `experiments/kindscope/PREREG_BEATQ3.md` at commit 2f0fb111040e8d519fc9599a29d043462159b7a5; drafts 1 and 2 (each
byte-identical to the plan at 58c6920c and 03d31da); the three reviews; independent read 1; both mend tables. No model
file, no file of log-probabilities and no KD or RF output beyond the files section 0 names was opened. The scripts of
this read ran on the two texts and on made costs, and are not kept.

**Verdict: fix first.** The rules, answers, bars and chances stand. The plan's own text forbids its freeze (item 1), and
two gates are red on a correct instrument as written (items 2 and 3).

## Checks run

- `check_stake.py` (Study at the pin), exit 0: `serves yes`; `rules yes 10 rules with 42 answers`.
- `Audit/prereview_check.py`, exit 0: `PASSED`. It does not compute the gates.
- Section 0's three scripts, taken from the plan and run on the scoring text: sha256 d9d0dedc…9228 and 17566912…0b14a as
  stated; 339 names; 1,077,623 / 355,348 / 61,614 / 489,799; 2,629 windows; 844 / 1,546 / 906; 2,928 kept second
  mentions (11,858 letters); swap `win.u8` 4590f3c9…8c018 and `starts.u64` 456e3468…ad5b7. All reproduce.
- KD's `pair.txt`, four sweeps, the one score and its tables: every sha256 prefix and number in section 0 matches.
- Recomputed: D1's carrier (lambda 0.0292 to 0.0923, d_s -0.9167 to -0.7691, t = -32.25); 0.6245 and 0.7316; D2's
  `|d_s|` (2.7e-9 to 7.8e-8, t = 2.70); R8d's second pair (|m| 0.00118, bound 0.00419, raw 0.00788, E0 0.00912); P on
  the stride bytes 3.311155; 664 cells' 12,468 second-mention letters. All reproduce except D2's `tau_s` (item 6).

## The earlier holes, the mend, the answers

- HOLES 1 to 13, RELATIONAL 1 to 13, BARS 1 to 14 and every item of read 1 have a change in the text or a kept reason
  that holds (RELATIONAL 7: the rotated null is printed; read 1 item 7a: KD had not printed the scores). One sentence
  the RELATIONAL review named under "Labels" is still there (item 5).
- Mend 2 changed no rule, answer, bar or chance (the stake block is byte-identical to draft 2's) and weakened no gate
  that read 1 did not show to be wrong.
- Exactly one answer of each of the ten rules can come true: all seeds equal, SE = 0, a refused or missing file, a
  non-finite value, a denominator of zero or below, F_A equal to its null's percentile. Each lands on one word.

## Open, each with its fix

1. **K's cell is empty.** Section 2 holds blanks and section 9 says the plan does not go to freeze with them.
   *Fix:* fill the slot when KD has printed the eight cells and their eight held-out scores. Add to section 2's rule that
   a cell whose held-out score is not finite is not a candidate (the sweep of mode 0, `n` = 15 read NaN at one rate, so
   a diverged cell is a real case). List in section 0 every total printed since 21:38 with its file before the freeze:
   `score_m0_k30_P5_n5.1500.txt` (written 21:41) and arm (f)'s seed-9 logs `x9-f-500.log`, `x9-f-1500.log` exist
   (names and times seen, contents not opened).

2. **Gate C4 is red on a correct instrument, and it voids all ten rules.** "P's files in the X slot give
   `S_in = S_far = 0` within 1e-12, `lambda_s = 0`". A file is f32; the instrument's P is f64. Measured on the scoring
   text with the real table: `B_P,IN - B_Pfile,IN` = 2.13e-8 bits, so `S_in` = 1.3e-8 at `D_in` = 1.7 (and
   `lambda_s > 0`), and `F_Pfile - F_P` = -6.2e-10, so `S_far` is about 3e-10. All are over 1e-12.
   *Fix:* "P in the X slot" is the instrument's own f64 array, the one the floor uses, bit for bit, never a file (as
   section 3.3 already takes the mixture at `lambda = 0`). The 1e-12 then holds.

3. **Gate D4 is red on a correct instrument, or reads rounding noise.** D4 serves KFAR, FFAR, KHALF, FHALF, KIN, FIN.
   a. "made A equal to P on IN (`D_in = 0`) reads KIN-VOID": with A a f32 file, `D_in` = 2.13e-8 bits with jackknife
   `se` = 1.27e-10, `D / se` = 168. The floor passes and KIN reads a word.
   b. "made A whose mention costs are R5c's second file reads KFAR-VOID and KHALF-VOID": through f32 natural logs and
   the division by ln 2, `F_A` is 2.8e-16 and not 0, and `D_far` against a made P is 2.1e-16. Whether `F_A` lies over its
   shuffle percentile then turns on summation order. Section 3.3's "`F` and every shuffle are exactly 0" is false in
   this form.
   *Fix:* form D4's made costs in memory in f64: A's IN costs and, for `D_far = 0`, its mention costs are copies of the
   array P uses; the second-file case takes 1 and 4 bits as f64 values with no round trip through natural logs (the
   sums are then exact and every `F` is 0).

4. **Two of gate C4's five plants can pass unconvicted.**
   a. MEM, "the X slot's T read at draw indices shifted by one": a cyclic shift leaves `b(T)`, a mean over the set, the
   same to about 1e-15, under 1e-12.
   b. HALF, "formed with seed `s + 1`'s denominators": C4 runs on made inputs and seed 9 only (it is not in the staked
   list), where seed `s + 1` has the same denominators when the five made seeds are the one exploring file.
   *Fix:* MEM, the X slot's `b(T)` is formed over windows 1 to 23,999 (window 0 dropped). HALF, the X slot's two
   denominators are multiplied by 1.01. Say which five files C4's five seeds are.

5. **An unproved sentence that a review named is still in the text** (section 3.3, "Why the bar sits where it does"):
   "and it reads alike on any predictor whatever its total bits". Nothing proves or measures it (RELATIONAL, "Labels").
   *Fix:* end the sentence at "arm (a)'s own gain at a seen name".

6. **D2's `tau_s` does not reproduce from its definition.** With `c_max` "the largest cost in bits among the X rows the
   quantities read", this read gets `tau_s` = 4.54e-7 to 4.88e-7 (`c_max` 3.67 to 3.79 by seed) and a largest
   `|d_s| / tau_s` of 0.171; the text has 5.10e-7 to 5.27e-7, `c_max` 4.125 and 0.147. The gate passes either way.
   *Fix:* restate the three numbers and the D2-RAW prereview row from the definition, or define `c_max` as computed.

7. **A second team needs two things the text does not hold.** `score400`'s starts are named ("ORIGIN-1's 400 scoring
   windows") and not defined: `numpy.random.default_rng(20261208).choice(len(text) - 128 - 2, 400, replace=False)`
   (`origin_measure.py` lines 70 and 71). The SplitMix64 stream from (seed, key) and its bounded draw, on which T, H and
   gate R6a rest, are named as "BEATQ-1's port" of code not yet written.
   *Fix:* put the first formula in section 2; put the stream derivation and `below`, with the CIRISHolon commit of
   `rng.rs`, in section 7's list of what the sheet holds.

## What I did not check

CIRISHolon's KD, kernel and exporter code beyond the window draw and the scoring starts; the power table's simulation;
R8f's chance of a false red (the plan calls its count a wager); BEATQ-1's made texts.
