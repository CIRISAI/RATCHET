# BEATQ-3: independent read 6 of the mend

What I read: `experiments/kindscope/PREREG_BEATQ3.md` at bb12b5790d2432586e0c1f1d05a6252d00c270b6. Sections 1 to 5, 6, 7
to 10, the R8f row, the ledger paragraph and mend 6's table I read directly. Parts of section 0 and of the earlier mend
tables I read in pieces or by search, relying on read 5 for the unchanged text (its diff from mend 6 touches R8f, one
seed line, one label in section 5 and one ledger sentence). I also read independent read 5, the stake blocks of drafts 1
and 6, the committed ledger and `/home/user/runs/kd/heldout_6000.txt`. I opened no model file, no file of
log-probabilities of any predictor and no class split. No script of this read is kept. The session was interrupted once
(a restart); HEAD and the reviews folder were checked again after it.

## Verdict: freeze

Read 5's one blocking item is answered. R8f's new criterion reproduces on its stated made rows, is green on a correct
instrument and red on its plant, and has power on rows of a language model's sharpness. Four nits remain. None changes a
rule, a bar, a chance or an answer, and a freeze can carry each.

The freeze itself is the research lead's. Before it is asked, the plan's own rule requires the ledger made again and
committed alone.

## Checks run

- `check_stake.py` (Study at the pin) exits 0: `serves yes`, `rules yes 10 rules with 42 answers`.
  `Audit/prereview_check.py` exits 0.
- **The stake block** is identical to draft 6's. Against draft 1's, every difference is mend 1's (renamed answers, NONE,
  KIN and FIN, the wider `runs:` line). No bar moved and no answer was dropped.
- **Exactly one answer.** A rule step written from section 2: five equal zeros read LEVEL; five equal nonzero values read
  the side of the sign; one NaN or one infinity reads VOID.
- **K's cell.** `heldout_6000.txt` has sha256 ae56a6be540a7b73511d6527db45647cd14dc494d5fbf5b694eac629fd5db3a3, written
  23:51:47 UTC on 2026-12-24. The least of its eight finite values is 2.701975402 (`m1_k32_P1_n1`, 6,000 steps, rate
  1e-1); the next is 2.714618883. That is the cell section 2 names, and the plan states the sha256 and the write time.
- **R8f, on the stated made rows at spread 3** (my own code, the plan's seeds and draw rule). At g = 2, 4 and 8, `μ̄`,
  `ρ̄` and `σ̄/10` match the text to the digits printed (at g = 8: -1.1305e-3, 1.307e-4, 1.562e-4). At g = 16, over the
  first 43 of the 100 sets: `μ̄` -8.335e-4, `σ̄/10` 6.60e-5, score 11.3; the correct instrument green (difference 1.8e-5
  against 3.8e-4); the plant red (8.3e-4 against 3.9e-4).
- **R8f on rows like a real predictor's** (a 5-byte back-off table counted on 3,000,000 bytes of TinyStories-valid, read
  on 400 held-out windows of the same file, 1.513 bits): g = 2 reaches the bar (score 11.9 on 3 sets); over 54 of the 100
  sets the correct instrument is green (5.8e-4 against 1.44e-3) and the plant red (3.07e-3 against 1.44e-3).
- **Other gates, formed here.** R-P: the pair table reads 3.311155 on the stride bytes and 3.311175 as a stream, the byte
  table 4.446643 and 4.446618, as printed; 49 scoring predictions have a pair never seen, so the plant without the half
  gives an infinite cost. R5a: the four class counts reproduce; the plant's 1,123,946 is IN plus the 46,323 mention
  letters that follow a letter. R6b and R6c on made data: green as stated, both plants convict. C1's constants: the
  kernel module's and the valid text's sha256 match the files on disk; the swap builder, run from the plan's text,
  gives both stated sha256. The other two scripts in the plan print the stated counts.

## Open, ranked (none blocks)

**1. Nit. R8f's `σ_j` as written gives NaN in floating point.** `c_kl = C_kl / (s_k s_l)` comes out a unit in the last
place over 1 on the diagonal (758 entries over one in modulus at g = 2 on the made rows, summed over 100 sets), so
`sqrt(1 - c²)` and `arcsin c` are NaN. In 20 of 20 trial sets the unclipped `W` was not finite. A literal instrument
then finds no `g` and reads "no power". The quantity is well defined in exact arithmetic, so an implementer clips.
*Fix:* "`c_kl` held in [-1, 1], `c_kk` = 1", as an instrument note, or in any later mend.

**2. Nit. Item 13 of "For the research lead" is behind the plan's own ledger.** It says F "sits near the frontier",
measured against the 5-byte table's 1.5121. The ledger committed at mend 6 (bc004e6f) holds KR's counted table at
1.2564 bits within arm (a)'s 4,400,248 bytes with no multiply-adds, against F's 1.5379, and arm (f) on seed 9 at 6,000
steps at 1.2809 (`f2/scores.tsv`). *Fix, to be said to the lead with the freeze ask:* at the 01:59:37 ledger, F at 1,500
steps is 0.28 bits over a counted table of its size. The rules read F against arm (a) and are unaffected.

**3. Nit. Section 0's ledger paragraph names only the first ledger** (00:01:33, 189 files, 763a2b68). The 495-file ledger
(bc004e6f) is named only in mend 6's paragraph. The sentence "the files of every committed ledger are seen together"
covers it.

**4. Nit. Digests cited for files since rewritten.** `kn/score.txt` and `kn/place.txt` were written again after 00:30, so
the digests section 0 gives (4caa4ae4…, ae78c19f…) are of copies no longer on disk. The ledger of 763a2b68 lists the old
ones. The numbers in `place.txt` that the plan quotes are unchanged.

## The ledger, judged on its merits

- **(a)** I ran the tool at 03:48:13 UTC: 669 files. Against the committed 495: 452 unchanged, 41 with a later write,
  2 gone (`kz/bar.txt`, `ke/plants.txt`), 176 new (kq, ky, d1u1, kz, kr, quiet, kl, ku, kh, f2, sota and others). Every
  committed row is on disk with its digest or a later write, but for the two gone, which the plan's sentence on deleted
  files covers. New files naming seeds 1 to 5 are training logs and totals. The state and window files under
  `/home/user/runs/exports/out/` are of seed 9 (arms (a) and (b)); I found no directory of seeds 1 to 5.
- **(b)** The text says plainly that its writers treat every listed file as seen, opened or not. It dates the chances and
  expected answers to draft 1 (58c6920c, 20:49:41 UTC, confirmed in git) and mend 1 (03d31dad, 21:22:55, confirmed).
- **(c)** No sentence reads as a present claim that "nothing is printed", "does not exist" or "will be read". The hits
  are dated past facts or quoted old sentences in mend tables. Item 13's "KT no file and KG two totals" is dated to the
  00:01:33 ledger. The one sentence the ledger now contradicts is nit 2.
- **(d)** The rule is to make the ledger again by the same command right before the freeze is asked, commit it alone, and
  not ask if it lists a file that reads a state, chart or per-position file of seeds 1 to 5. A freeze commit that changes
  only status lines keeps it. Newer files on disk than the committed copy are no reason to withhold.

## Run from the text alone

A second team can form the quantities, windows, gates and R8f's made rows from the text, with the one clip of nit 1 and
with CIRISHolon's exports for the predictors.

## What I did not check

- R8f's last 57 sets at spread 3, so the printed `Q̄` of -8.062e-4 is not reproduced to its digits; its "no power" claim
  at spread 1; R8f on any real predictor's rows.
- R5b, C3, C3b, C3k, C5a, C7 and S1, which need exports or were not formed; the gates earlier reads formed.
- CIRISHolon's trainer, kernel and exporter code; the power table's simulation; section 9's costs.
