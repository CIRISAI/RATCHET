# BEATQ-3: independent read 5 of the mend

What I read: `experiments/kindscope/PREREG_BEATQ3.md` at c1e4f6bf39ec7b8fdfa594b4c6c2c29e0945c8f4, all of it. I also
read draft 1 and draft 5 (their stake blocks diffed against the plan's), independent read 4, the five mend tables, the
committed ledger `study/forward/beat.quality/SEEN_LEDGER.md` (763a2b68) and `/home/user/runs/kd/heldout_6000.txt`. I
opened no model file, no file of log-probabilities and no class split. I read the totals column of
`/home/user/runs/f2/scores.tsv` (see the ledger item). Every script in this read ran on made data under the slot, and
none is kept.

## Verdict: fix first

One item blocks. Gate R8f, as mend 5 restates it, goes red on a correct instrument with a large chance on made
predictor rows of two ordinary shapes. That voids KCAL and FCAL. The 0.95 share that sets its false-red chance of
2.73e-12 belongs to mend 4's made rows, and the text does not say how those rows were built. Everything else holds,
or is a nit a freeze could carry. K's cell is the one the plan's rule gives. The ledger form meets PROCESS.md, and the
plan states the rule that covers the newer files on disk.

## Checks run

- `check_stake.py` (Study at the pin) exits 0. It prints `serves yes` and `rules yes 10 rules with 42 answers`.
  `Audit/prereview_check.py` exits 0 and prints `PASSED`.
- **The stake block.** The plan's block matches draft 5's byte for byte (`diff` prints nothing). Every change from
  draft 1's block was made at mend 1:
  - SPELLER/CARRIER renamed INSIDE/FAR, and NONE added (KFAR-LEVEL 0.25 → 0.20 with NONE 0.05; FFAR-LEVEL 0.55 → 0.53
    with NONE 0.02).
  - KIN and FIN added.
  - WORSE/BETTER renamed OVER/UNDER, with the same chances.
  - The `runs:` line was widened.

  No bar moved, no answer was dropped, and no expected answer changed meaning except through those renames, which mend
  1's table records.
- **Earlier holes.** Every item of the three reviews and of reads 1 to 4 has a change I can find in the text, or a kept
  reason that holds. Read 4: item 1 is answered by the ledger and mend 5's entry; item 2 by R8f at 100 sets (see item 1
  below: the restatement fixes the plant's power but brings a false red); item 3 by the restated paragraph after the
  block; item 4 by the path and sha256.
- **Exactly one answer, degenerate cases.** I ran the rule step on per-seed values:
  - All five equal at 0 reads LEVEL, and all five equal at 0.3 reads the positive side through the `SE = 0` branch.
  - With that branch removed, both read VOID, so D3's plant convicts.
  - One NaN, or one infinity, reads VOID.
  - A zero denominator gives a share that is not finite, so the rule reads VOID (read 4 and mend 3's D4 cases).
  - A refused file turns C1 red, so the rule reads VOID.

  Every case lands on one word.
- **Gates formed here (not formed by earlier reads):**
  - **D3:** green as stated; its plant convicts.
  - **D5:** the three sets give 5, 0 and 2. The `> 1/2` plant gives 3 (SPLIT) on the first set, so it convicts.
  - **D6:** the first set's NONE quantity is 0.0271 (NONE) and the second's is 0.2071 (not NONE), as stated.
  - **C2:** made rows (logit spread 0.5, 3 and 10), log-softmax in f64, written as f32 and read back. The largest
    `|Σ exp − 1|` is 4.3e-8 to 6.2e-8 against 2.0e-5, so a correct instrument is green. The plant (one window's rows ×
    1.001) reads 1.8e-3 to 5.4e-3, so it is red.
  - **R8f:** formed as mend 5 restates it (below).
- **K's cell.** I opened `/home/user/runs/kd/heldout_6000.txt`: sha256 ae56a6be540a7b73511d6527db45647cd14dc494d5fbf5b694eac629fd5db3a3, last
  written 2026-12-24 23:51:47 UTC. All eight values are finite. The least is 2.701975402 on line 12
  (`m1_k32_P1_n1`, rate 1e-1, 6,000 steps, 9,216 multiply-adds a byte, tables 8ef4d49f…). The next is 2.714618883, so
  there is no tie. This is the cell section 2 names. The plan states the file's sha256 and its write time, in section 2
  and in section 0's mend-5 entry.

## Open, ranked

**1. BLOCKS. R8f is red on a correct instrument with a large chance on made rows the text does not exclude.**

I formed R8f as section 6.2 states it, with 51,200 made rows of 256 (seed `default_rng(20261224 + 95)`, logits normal at a spread of 3 or 1) written as f32 natural logs and read back:
- Pairs of positions blurred by averaging.
- The outcomes drawn from the unblurred rows.
- The correct null drawn from the blurred rows, and the plant's null from the unblurred rows with the blurred rows' sums
  and bins.
- One draw a position over the 20 bins, which has the same law as the byte draw for every bin count.

Results, as the share of sets reading `Q < 0`:

| made rows (normal logits) | correct instrument | plant |
|---|---|---|
| spread 3 | 21 of 30 (0.70); mean `Q` −7.3e-4, sd 2.4e-3 | 16 of 30 (0.53) |
| spread 1 | 18 of 30 (0.60); mean `Q` −3.9e-5, sd 2.5e-4 | 18 of 30 (0.60); mean `Q` −1.8e-5 |

At a share of 0.70, fewer than 75 of 100 comes with chance 0.837. At 0.60 the chance is 0.999. So a correct instrument
turns R8f red, and KCAL and FCAL read VOID, on rows like these.

The sign is right: by concavity `E[Q] < 0`, and the expected bin sums agree exactly within each blurred pair. But the
shift of one pair-blur is small beside the spread of a single `ECE`, so the share sits near one half, and at spread 1 the correct instrument and the plant cannot be told apart in 30 sets, unless the rows
are of the kind mend 4 used. The text does not say how mend 4's rows were built, so its 0.95 cannot be reproduced and
does not carry. Section 5 already calls the share on real rows a wager. A gate whose green turns on that wager is the
kind PROCESS.md says to settle before the freeze: once frozen, a red gate is mended only by an amendment.

*Fix* (on made data, before the freeze; this sets the criterion and changes no rule):
- Derive R8f's criterion from each set's own rows rather than from a count against a fixed share.
- For each set the shift is known before any outcome is read: `E[ECE] − E[N̄] ≈ (1/51,200) Σ_k sqrt(2/π) (sqrt(Σ_pos r_k(1 − r_k)) − sqrt(Σ_pos q_k(1 − q_k)))`. Here `r_k` is the bin-`k` mass of the unblurred row and `q_k` that of the blurred row, and Goldstein's bound (gate R8c's form) holds the remainder.
- Blur over groups large enough that the predicted mean shift over 100 sets is at least 8 standard errors of that mean (pairs if that suffices, groups of 4, 8 or 16 if not; the instrument prints the group size).
- Green when the mean of the 100 values of `Q` lies within 4 standard errors (plus the Goldstein remainder) of the predicted shift.
- The plant's null has a predicted shift of 0, so its mean sits 8 or more standard errors from the correct prediction, which convicts it.
- State the made rows used to show this, with their seed and construction, so a second team gets the same numbers.

**2. Nit. The committed ledger lists three files that no longer exist, and the remade ledger will not carry them.**

I ran `python3 -I /home/user/briefs/tools/seen_ledger.py` at 00:25:44 UTC. It lists 277 files; the committed copy
lists 189. Of the committed rows:
- 180 are unchanged: each file is there with the same sha256.
- 6 have a later write, which the tool now shows:
  - `f2/scores.tsv` (23:54:30 → 00:19:20)
  - `kr/cost_c6.txt`
  - `ka/cells/f36t.log`
  - `kv/cell_c8_first2430910.txt`
  - `kv/mem.log`
  - `kg/train_r32.1500.log`
- 3 are gone, with no later write: `kr/repro0.txt`, `kr/reproduce_after.txt` and `kw/check.txt`.

91 files are newer than the commit (00:04:57 to 00:25:36). Among them are KG's `score_r32.txt` and `score_whole.txt`,
KR, KV, KW and KZ files, and worker logs for arms (a) and (b) on exploring seeds 10 to 12 and for (f) on seeds 2 to 5.
`scores.tsv` now also holds F1500 seed 5 (1.5538) and F500 seeds 2 to 5 (1.8361, 1.8418, 1.8394, 1.8317). Those are
totals of staked seeds, which section 0 allows. None of the new names marks a state, chart or per-position file of
seeds 1 to 5. The one per-window file is `ka/cells/arm_f36t.s9.1500.windows.tsv`, on the exploring seed.

The plan's rule covers all of this: the ledger is made again and committed alone immediately before the freeze is
asked, and the freeze commit changes only status lines. A freeze commit can keep that rule. *Fix:* one sentence in
section 0 saying that the files of every committed ledger are seen together, so a file deleted between ledgers stays on
the record. The git history already holds it.

**3. Nit.** Section 0 says "(189 files)" and names commit 763a2b68. After the remade ledger, those two describe the
mend-5 copy. The rule sentence already says what happens next, so this needs no change before the freeze. The remade
ledger's commit message should name both counts.

## The ledger, judged on its merits

- **(a)** As above. Every committed row either matches the file now on disk, or the tool shows a later write for it,
  except the three deleted files.
- **(b)** The plan says plainly that its writers treat every file the ledger lists as seen, opened or not. It dates the
  chances and expected answers to draft 1 (58c6920c, which git shows at 2026-12-24 20:49:41 UTC) and to mend 1
  (03d31dad, 21:22:55, git agrees). It says drafts 2 to 5 carry mend 1's block byte for byte; my diff agrees for draft
  5. Of the 189 rows, two are timed before 20:49:41 and the first lane file after it is `kd/pair.txt` at 21:28:33. I
  checked both against the committed ledger.
- **(c)** None of "nothing is printed", "not yet", "does not exist", "will be read" or "names every total" appears in
  the plan text as a present claim. The "did not exist" hits (lines 171, 501, 1415) are dated past facts, and they are
  true. Item 13's "At the ledger of 00:01:33 UTC KT has no file and KG has two seed-9 totals" is dated, and it held at
  that time.
- **(d)** The rule is to make the ledger again by the same command right before the freeze is asked, commit it alone,
  and withhold the ask if any file reads a state, chart or per-position file of seeds 1 to 5. A freeze commit that
  changes only the status lines can keep it. On the disk as I read it the condition holds.

This is the form BEATQ-1's seventh read judged, and it meets PROCESS.md's rule that a plan list what was looked at
before it was written. The ledger being newer on disk than the committed copy is no reason to withhold freeze here.

## Run from the text alone

A second team could form the classes, mentions, `F`, the matched mixture, the windows, the streams, the counted table
and the calibration quantity from the text, and it can now name K's cell from the file. It would still need to ask how
R8f's made rows were built (item 1).

## What I did not check

- CIRISHolon's KD, KG, kernel and exporter code.
- D1, D2, C4, R5c, R5d, R5e, R8a to R8e, T5-FAR, T5-MEM and D4, which earlier reads and mends formed.
- R8f on any rows but my own two made shapes.
- Any gate that needs the real seed-9 exports.
- The power table's simulation.
