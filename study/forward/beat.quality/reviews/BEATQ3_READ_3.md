# BEATQ-3: independent read 3 of the mend

Read: `experiments/kindscope/PREREG_BEATQ3.md` at commit 8aa2f1fd8fabf130ac9482ca0bf6bcefbbeb5e28, whole; the drafts
(stake blocks and what mend 3 removed); the three reviews; independent reads 1 and 2; the mend tables. No model file, no
file of log-probabilities and no score of the process K or of arm (f) was opened. Scripts ran on the two texts (counts
only, on the scoring text), on made data, and on windows of TinyStories-valid; they are not kept. The floor P's class
split was not computed.

## Verdict on the text, K's cell set aside: fix first

K's cell is still unnamed (`/home/user/runs/kd/heldout_6000.txt` did not exist at 23:01 UTC), so the plan's own "What
stops the freeze" holds and no reader can say freeze for the whole plan. With that condition set aside, one item blocks
(item 1) and it is a correction of the record that goes into the same edit as K's cell. The rules, answers, bars,
chances and expected answers stand. Items 2 to 7 are nits a freeze could carry, though each is a clause.

## Checks run

- `check_stake.py` (Study at the pin), exit 0: `serves yes`; `rules yes 10 rules with 42 answers`.
- `Audit/prereview_check.py`, exit 0: `PASSED`. It does not compute any gate.
- T5, a 5-byte back-off table built here (arm (a)'s 24,000 seed-9 draws by section 7's stream; u(s) the count of
  different bytes after s), exports written as f32 files and read back, on windows cut from bytes 3,072,000 to
  5,071,999 of TinyStories-valid with section 0's swap script: 372,375 entries; 77 deep cells, largest spread 0.0;
  11,560 kept letters with unchanged context, largest difference 0.0. Green. Plants: (i) spread 16.4, (ii) difference
  30.2, (iii) 27.2, (c) a table of the first 3,072,000 bytes differs by 15.8 nats. All red. T5-MEM: `M` 0.1777, `O`
  0.1543, `se_D` 0.0027, floor 0.1434, 24,000 of 24,000 positive; `b(T) − b(H)` reads −0.1777, red. The leave-one-out
  form equals a recount without the window exactly (two windows, a 400-window table). Every number of mend 3 reproduces.
- On the scoring text (counts only): 93 deep cells, 248 second-mention letters; 10,811 of 11,858 kept letters; swap
  `win.u8` 4590f3c9…c8018 and `starts.u64` 456e3468…ad5b7. All reproduce. The `score400` formula gives KN's 400 starts.
- D3: five equal values of 0.0 and of 0.3 have `sd` 0.0 exactly. D4's `F_A = 0` case and R8f, formed on made data:
  items 3 and 2.
- Earlier holes: every item of the three reviews and of reads 1 and 2 has its change in the text or a kept reason that
  holds, except read 2 item 1, which is the held cell (and item 1 below for its list of totals). Mend 3 changed no
  rule, answer, bar or chance and dropped no answer.
- Exactly one answer of each rule: all equal, `SE = 0`, a refused file, a non-finite value, a zero denominator. Each
  lands on one word.

## Open, ranked

**1. BLOCKS. The list of what had been printed is incomplete at the mend's own commit time (22:45:38).**
Section 0 says "every total printed since mend 2, each with its file", and sections 2, 9 and item 13 say KD had printed
six of the eight cells' scores. File times show all eight: `score_m0_k30_P5_n15.6000.txt` (22:18) and
`score_m1_k32_P1_n1.6000.txt` (22:26) are not listed. Item 13 says arm (f)'s only score is 1.8376 at 500 steps, and
section 0 cites running lines of `x9-f-1500.log`; `arm_f.s9.1500.bin` was written at 22:23 and the log's last write is
22:23. `/home/user/runs/kn/pursuit.txt` (22:16) is not named either. This read opened none of these. The plan's own
sentence requires each such total named with its file before the freeze.
*Fix:* in the edit that writes K's cell, add the two KD scores, arm (f)'s 1,500-step score and any total in KN's later
files, each with its file and sha256; restate "six" as eight in sections 2 and 9 and item 13, and item 13's range and
arm (f) sentence. No chance or answer moves.

**2. Nit. R8f's plant has two readings, and the more direct one in code does not convict.**
"The null drawn from the outcome rows in place of the blurred rows". Read as A's whole null (draws and bins from A's
rows), 17 to 20 of 20 made sets still read `Q < 0` (three made A's of 12,800 rows): the gate stays green. Read as
outcomes drawn from A's rows with the sums and bins of the blurred rows, 7 to 9 of 20 read under: red. The parenthesis
("Q centres on zero") is true of the second reading only. A wrong choice stops the run at the gate, so it fails safe.
*Fix:* "each null draw takes its outcomes from A's unblurred rows and keeps the blurred rows' sums and bins".

**3. Nit. The far rules' second floor (`F_A` over its shuffle null) has no planted fault.**
D4's plant removes the denominator floor only. In D4's `F_A = 0` case, a made P with equal costs at names gives
`D_far = 0` and the rule reads VOID by the non-finite clause with or without the shuffle floor. G-RULE enters per-seed
values and does not reach it.
*Fix:* a D4 case only that floor can void, with its removal as the plant: made A as in the `F_A = 0` case, made P 3.5
bits at a first mention and 4.0 at a second (`D_far = 0.5`, `se = 0`, the denominator floor passes, `F_A = 0` is not
over the 95th percentile; formed here on made mentions).

**4. Nit. `n(s)` and `u(s)` are not defined.** Section 0 gives the back-off formula and section 7's sheet points to it.
A second team needs: `n(s)` the sum of `n(s, x)`, `u(s)` the count of different bytes counted after `s` (ntable.rs at
90236eef2, checked here). A wrong `u` would turn T5-FAR (c) red.
*Fix:* add that sentence to section 0.

**5. Nit. The shuffle's generator is not said to be fresh.** `default_rng(20261224 + 93)` with no word on whether each
predictor and seed starts it again. The two instruments compare the 95th percentile within 1e-6 and it floors four
rules. *Fix:* "a new generator for each predictor and seed".

**6. Nit. No gate checks a T export's `win.u8` against the text.** C1 excludes rule T from the bytes-at-each-start
check (K's starts differ from A's, which only the starts clause needs). R6a reads starts alone; C3b the first 64
windows. *Fix:* C1's `win.u8` clause reads "for every rule but `swap`".

**7. Nit. "Every predictor" in C3 and C7** includes A16 and T5, which export no `score400`. *Fix:* "every predictor
that exports the file".

## Run from the text alone

A second team can form the classes, mentions, `F`, the mixture, the windows, the streams and the calibration quantity
from the text; this read did so for the stream, the swap, T5 and the counts and got the text's numbers. What it would
have to ask: item 4, item 5, item 2 (for the gate), and, until the cell is written, which K. D4's made costs for the 3
and 5 standard error cases are not spelled out; one natural construction formed here passes at 5 (`F_A` 0.72 against a
shuffle percentile of 0.012).

## What I did not check

CIRISHolon's KD, kernel and exporter code beyond `ntable.rs`; D1, D2, C4 and R8d's second pair, which reads 1 and 2 and
the mends computed; the gates that need arm (a)'s, K's or F's seed-9 files (R5d, R5e, R6b, R6c, R8a to R8e on real
rows); the power table's simulation.
