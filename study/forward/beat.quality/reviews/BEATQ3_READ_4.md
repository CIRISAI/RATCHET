# BEATQ-3: independent read 4 of the mend

Read: `experiments/kindscope/PREREG_BEATQ3.md` at commit 36c7aa3378062334503868fae67708199ff977d3, whole where mend 4
touched it and in sections 0, 2, 3.5, 3.6, 6, 7 and 9; draft 4 (byte-identical to the plan at 8aa2f1fd); the three
reviews; independent reads 1 to 3; the four mend tables; the diff of mend 4. No model file, no file of
log-probabilities, no class split and no file of K's held-out scores was opened. File names, write times and sha256
under `/home/user/runs` were listed; the totals mend 4 cites were checked in their files; the totals column of
`/home/user/runs/f2/scores.tsv` for arm (f) was read (item 1). One script of this read ran on TinyStories-valid
(below) and is not kept.

## Verdict on the text, K's cell set aside: fix first

K's cell is still unnamed: `/home/user/runs/kd/heldout_6000.txt` did not exist at 23:33 or 23:55 UTC (a file
`/home/user/runs/kg/heldout_6000.tmp` was being written at 23:35 and was not opened). So the plan's own "What stops the
freeze" holds and no reader can say freeze for the whole plan. With that one condition set aside, one item blocks
(item 1), the same kind of item read 3 found: the list of totals looked at misses KD-lane files the plan's own
sentence (section 0, line 187) requires named. It goes into the edit that writes K's cell. The rules, answers, bars,
chances and expected answers stand; mend 4 changed none of them and dropped no answer (the stake block is
byte-identical to draft 4's). Items 2 to 4 are nits a freeze could carry.

## Checks run

- `check_stake.py` (Study at the pin), exit 0: `serves yes`; `rules yes 10 rules with 42 answers`.
- `Audit/prereview_check.py`, exit 0: `PASSED`.
- Mend 4's cited files: sha256 prefixes of `score_m0_k30_P5_n15.6000.txt` (436abb78), `score_m1_k32_P1_n1.6000.txt`
  (532cf179), `kn/pursuit.txt` (98a6b65f), `kn/pack.txt` (a4776d42), `kn/speed.txt` (2fb6d1b6), `x9-f-1500.log`
  (7997351a), `arm_f.s9.1500.bin` (17eeaafa) match the text; 2.9270, 2.7107 and 1.5379 are in their files; 0.3826,
  0.5989, 0.1000 and 0.0258 recompute.
- The counted-table gates, by a script of this read: a 5-byte table by section 0's formula (`n(s, x)`, `n(s)` their
  sum, `u(s)` the count of different bytes after `s`, a context never counted passing `p_{l−1}` on, `p_{−1} = 1/256`),
  counted from place 1 with contexts inside the window on 1,500 windows of 129 bytes of the first 3,000,000 bytes of
  TinyStories-valid; H 1,500 other windows of the 129-byte grid; target log-probabilities rounded to f32 as the file
  holds them. T5-MEM: `M` 0.7012, `O` 0.6987, `se_D` 0.0156, floor 0.6362, green; `b_−w(w) − b(w)` over zero on 1,500 of
  1,500; `M − O = b(H) − b_−(T)` holds to 1e-12; the leave-one-out form equals a recount without the window exactly
  (0.0 on two windows). Plant `b(T) − b(H)` reads −0.7012, red. Plant (c), a table of bytes 3,000,000 to 5,999,999
  offered as T5: window means differ by up to 2.099 bits, red. T5-FAR (b)'s premise: a byte 6 back changed leaves the
  target's f32 log-probability equal bit for bit; a byte 5 back changed does not. The gates are green on a correct
  table and red on their plants.
- Mend 4's gate changes: D4's new case (P 3.5 and 4.0 bits at mentions, `F_A = 0` with its 200 shuffles 0.0 and their
  95th percentile 0.0) reads VOID through the second floor and LEVEL with that floor removed: one answer each, the
  plant convicts. C1's `win.u8` clause excludes `swap` alone, whose windows hold replaced bytes by construction. C3 and
  C7 now read only predictors that export the file. `n(s)`, `u(s)` and the fresh generator are in the text.
- Earlier holes: every item of the three reviews and of reads 1 to 3 has its change in the text or a kept reason that
  holds, except read 3 item 2 (item 2 below: the reading is now one, the plant's power is measured weak and kept).
- Exactly one answer of each rule: all equal (`sd` 0, `t` not finite, VOID), `SE = 0`, a refused file (a red C1),
  a non-finite value, a zero denominator, `F_A` equal to its null's percentile. Each lands on one word; mend 4 changed
  no rule step.

## Open, ranked

**1. BLOCKS. The list of totals looked at is incomplete again, by the plan's own sentence.**
Section 0 (line 187): "Whatever total bits the KD and RF lanes print on seed 9 before the freeze are looked at, and the
text names each with its file before the freeze." Not named:
- `/home/user/runs/kd-look/sweep_hi_m1_k32_P1_n1.txt` (written 21:58:10, sha256 ac7aa05e…bdeb) and
  `/home/user/runs/kd-look/sweep_hi_m0_k30_P5_n1.txt` (22:00:25, ca744b20…6a6e): KD-lane rate sweeps, written before
  mend 3's commit. Their first lines repeat the sweep's 1e-1 values; the rest of each file was not read here. Two of the
  four shapes chose 1e-1, the edge of the swept grid, so these files bear on the rate the cell rule takes; the rule
  (section 2) fixes the rate to the four-rate sweep, and the text should say so beside the files.
- Since mend 4's commit, RF-lane totals on staked seeds, in `/home/user/runs/f2/scores.tsv` (last written 23:54:30):
  arm (f) at 1,500 steps seeds 1 to 4, 1.5517, 1.5483, 1.5546, 1.5394, and seed 1 at 500 steps, 1.8408. These are
  totals, which the plan allows to be read before the freeze; they must be named.
- Mend 4 widened the list's scope to KN (pursuit, pack, speed) without saying the scope; the same window holds KE's
  `score.txt` (22:28), `paired.txt` (22:33) and `pursuit.txt` (22:43), KC's `read.txt` (22:54), KG's `bar_*.txt`
  (23:02 to 23:13) and the arms (b), (d) and (e) rows of `scores.tsv`, none named.
*Fix:* in the edit that writes K's cell, (a) name the two `kd-look` files with time and sha256, and state that the cell
rule's rate is the four-rate sweep's whatever they hold; (b) name every RF total in `scores.tsv` with the file's sha256
at that edit; (c) state the list's scope once, as every text file under `/home/user/runs`, and take in the ledger
(`python3 -I /home/user/briefs/tools/seen_ledger.py`) as `study/forward/beat.quality/SEEN_LEDGER.md`, committed alone
right before the freeze is asked, with section 0 saying its writers treat every file it lists as seen. No chance or
answer moves.

**2. Nit. R8f's plant convicts with chance 0.950 on mend 4's made rows, and did not convict on mend 4's one run.**
The reading is now single (read 3 item 2 is answered in words). Mend 4's own numbers: correct 19 of 20 under, plant 15
of 20 under, which is green, so the plant was not caught; read 3's made rows gave the plant 7 to 9 of 20. The gate's
power turns on the rows, and the exploring A's rows are unread. It fails safe (a plant not caught stops the run), so a
freeze can carry it, at the price of an amendment if it fires. Mend 4 kept the criterion as the research lead's; before
the freeze, on made data, the criterion is the draft's to set (PROCESS.md section 8 reserves a criterion changed after a
look).
*Fix:* 100 made sets in place of 20, green at 75 or more reading `Q < 0`, red under 75. At the plant's share 0.544 the
chance of 75 or more of 100 is 1.7e-5; at mend 4's correct share (19 of 20, 0.95) the chance of fewer than 75 is
2.7e-12 (binomial sums computed by this read). The correct share on real rows stays a wager, as now.

**3. Nit. The paragraph after the stake block says mend 4 "looked at the totals mend 3's list left out"**; with item 1
it is "some of them". *Fix:* restate it with item 1's edit.

**4. Nit. Section 2 says the held-out file is written by "CIRISHolon's lane/kg" at `/home/user/runs/kd/`**; the file
in progress is under `/home/user/runs/kg/` (`heldout_6000.tmp`). *Fix:* name the path the file lands at when the cell
is written, with its sha256.

## Run from the text alone

With K's cell set aside, a second team can form the classes, mentions, `F`, the mixture, the windows, the streams, the
counted table, its leave-one-out and the calibration quantity from the text: this read formed the counted table and
T5-MEM from the text's definitions alone and got the stated relations. What it would still have to ask: which K (the
cell), and which files had been seen (item 1).

## What I did not check

CIRISHolon's KD, KG, kernel and exporter code; D1, D2, C4, R8a to R8e and R8d's second pair, which earlier reads and
mends computed; the gates that need the real seed-9 exports of A, K, F1500 and T5; the power table's simulation; R8f
on any rows (its shares above are mend 4's and read 3's); the contents of the two `kd-look` files beyond their first
lines as the ledger prints them.
