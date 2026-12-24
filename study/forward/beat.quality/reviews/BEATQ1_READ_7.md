# BEATQ-1, independent read 7 of the mend (PROCESS.md, a registration's life, step 5)

Plan read: `experiments/kindscope/PREREG_BEATQ1.md` at ff608c74a2dc9b6b17928c0cd0e71fb593b1dc19, whole. Also read:
reads 4, 5 and 6 whole, the Mend 7 table and the six earlier tables, the stake blocks of drafts 1 to 7 against this
text, the committed ledger `study/forward/beat.quality/SEEN_LEDGER.md` (4b17ebc8), the ledger tool, `PROCESS.md`, the
context file with its two last sections, and CIRISHolon's `beat.rs` (`fn tensors`), read only. I had not seen the plan
before and wrote none of its reviews or reads. One pass. The plan was not edited. No weights file, state or export of
any model was opened. I read the new files of the ledger by name and their first lines, to see whether any reads a
state of seeds 1 to 5.

**Verdict: freeze.** Every point of read 6 is answered by a change I can find in the text. No mend moved a bar,
changed a chance or expected answer, dropped an answer or removed a gate. Both checkers pass. The six gates I formed
on made data that no earlier read formed read green on a correct instrument and red on their plants. The ledger meets
`PROCESS.md` as the plan uses it, and its rule for being made again before the freeze can be kept by a freeze commit
that changes only the status lines. Three nits remain; a freeze can carry each.

## Read 6's points, against this text

| read 6 | where answered | holds |
|---|---|---|
| 1. G-SECOND-READ says nothing is printed on the exploring pair; KP line has no domain | section 8 row G-SECOND-READ (line 693); section 0 lines 179 to 186 | yes. The sentence now names what this side does not print and points at section 0 and the ledger for what the other side printed; the KP line names seed 9, the file and its lane commit, and arm (b) at seed 9, 1.6734 |
| 2. C4 serves CALNULL with no clause | C4 (line 619): "CALNULL through CAL's floor and null, which it shares" | yes |
| 3. "its label and name" reads two ways | C4 (line 619): "its bits and the bin of j + 1, keeping its own label and name" | yes; read 6 found either reading convicts |

## What I ran

- `check_stake.py` (CIRIS_STUDY at the pin): `serves yes`; `rules yes 6 rules with 24 answers`; exit 0.
- `Audit/prereview_check.py` (under `slot`): `PASSED`; notes on the branch blocks only.
- `study.py check study/forward/beat.quality/records` (under `slot`): 21 records, 18 hold, 3 pending, 0 fail.
- The stake block of this text against each kept draft: identical to drafts 2 to 7; against draft 1 it differs in
  `rerun:` alone (mend 1). The kept draft 1 is byte-identical to the file at 276edfd6; the kept draft 7 is
  byte-identical to the plan at 1200436 (mend 6). The chances, expected answers, answer words and `t = ±2` bars are
  draft 1's.
- Made data under `slot` (numpy; the scoring text by its sha256 325732e6…; no model):

| gate | what was formed | read |
|---|---|---|
| R5a | the three classes on `stride:0:129:15503` of the real scoring text | disjoint, sum 1,984,384 = N; counts 1,123,946, 367,325, 493,113, as section 0 states: green |
| R5a plant | "other" taken as "not a letter" | sum short by 21,880: red |
| R5b | 40 made windows (`default_rng(20261224 + 51)`): first and second mentions, a name at index 0, a partial earlier occurrence, a name whose last letter is at index 128 | finder's counts (16 first, 8 second, 61 and 29 letters, 16 neither) equal the planted counts: green |
| R5b plant | a token ending at index 128 counted as whole | 24 first, 16 second: red |
| R6b | made f32 target files, T and H of 24,000 × 128; T's target probabilities set to `0.95 P + 0.05` | `M` rises by 0.177474, the made file loses 0.177474, difference 0.0, under 1e-9: green |
| R6b plant | T and H swapped | rise −0.177474, off by 0.355: red |
| R7h | two made trained-like feed-forward sets in (a)'s shapes (channel 0.684, 0.690), the plant of 57, 66, 76, 86, 95 units × 5 | planted `t = 38.8`, CHANNEL-A-MORE; swapped CHANNEL-A-LESS; empty `SE = 0`, CHANNEL-LEVEL: green |
| R7h plant | the slots read in reverse | CHANNEL-A-LESS where A-MORE is required: red |
| R7e | tensor list of `beat.rs` `fn tensors` for each arm | (a) 25 tensors, 1,100,035 numbers; (b) 64 tensors, 3,201,024 numbers; every feed-forward set 147,456 and 147,456: green |
| R7e plant | set index off by one | an attention `qkv` of 110,592 read as `fc`: red |

## Degenerate cases

All `d_s` zero: `SE = 0`, LEVEL. All equal and not zero: the side of `m`. NaN or infinity in any value a rule reads:
`-VOID`, checked before the branch on `SE`, so a non-finite `t` never falls to LEVEL. A refused file: C1 red, or under
five seed pairs, `-VOID`. AGREE with every CKA equal: `G = 0`, every `G_(i) = 0`, LEVEL. CALNULL at counts 0, 1 to 9
and 10, `ECE` equal to its percentile (not over), `ECE` between `N̄` and the percentile, fewer than ten trained models
passing (`-VOID`). One answer for each rule in each case. The rules' `-VOID` lists and section 6's "serves" column are
one map.

## The ledger (judged against PROCESS.md)

(a) I ran `python3 -I /home/user/briefs/tools/seen_ledger.py` at 23:42:14 UTC: 156 files. Every one of the committed
ledger's 106 files exists. 100 have the committed digest. Six have a later write and a new digest:
`/home/user/runs/f2/scores.tsv` (23:41:04), `kg/control.txt` (23:19:45), `kc/suite.txt` (23:20:36),
`kq/reproduce.txt` (23:22:28), `km/read.txt` (23:36:44), `km/export.txt` (23:23:01). 50 files are new since the
commit, all written after it (23:23:02 to 23:42:11): training logs of arms (a) and (b) at 375 steps, of arms (c), (d),
(e) and (f) at seeds 1 to 5, `f2/stats/f2stats-2340.txt` (paired totals of (a) against (b), (e) and others), KG, KQ,
KW, KA and KM outputs on seed 9 or on counted tables, and `count/measure.txt` (sizes of another text). Every one is a
total or a read of the exploring pair or of a counted table; none reads a state, chart or per-position file of seeds
1 to 5. The plan's rule covers them: they go on the ledger made again before the freeze is asked, and the plan treats
every file listed there as seen.

(b) Yes. Section 0 says plainly that the writers treat every file the ledger lists as seen, whether opened or not, and
that the stake block's chances and expected answers are draft 1's, commit 276edfd6, 2026-12-24 19:42:32 UTC. Git gives
that commit at 19:42:32 +0000. The two ledger files written before it (the 25-step logs at 18:50) are named and used
only for the export cost.

(c) No sentence of the plan's live sections contradicts the ledger. A search for "nothing is printed", "not yet",
"does not exist", "will be read", "being trained" and "unread" finds them only in the mend tables (which describe the
drafts they answered, as the last paragraph of the plan says) and in R7h's "the other arm's unread channel level",
which is true: no instrument of this side has read it.

(d) Yes. The rule: immediately before the research lead is asked for the freeze, the ledger is made again by the same
command and committed alone; the freeze commit changes only the status lines. The ledger is a file beside the plan, so
making it again touches no line of the plan, and the plan's sentence "made at 23:17:09 UTC ... (106 files) and
committed alone (4b17ebc8…)" stays true as history, pinned to that commit. `PROCESS.md` asks that a frozen text not
state less than was seen; with the rule kept, the plan's "every file it lists" points at the copy committed just
before the freeze, which lists everything printed up to then. The rule holds.

## Still open, ranked (all nits; a freeze can carry each)

1. **Which copy of the ledger section 0 means.** Section 0 names the path and also the 23:17:09 copy (106 files,
   4b17ebc8). Once the ledger is made again, the file at the path lists more. A stranger can resolve it by the commit,
   and "every file it lists" reads naturally as the latest copy. **Fix** (for the research lead, if wanted, before the
   freeze; not needed for it): "the copy of the ledger committed last before the freeze commit is the one this
   paragraph means".
2. **No stated step if a re-made ledger shows a read of seeds 1 to 5.** The tool lists text outputs; if a line of the
   re-made ledger read a state of seeds 1 to 5 of (a) or (b), the plan does not say the freeze is then not asked.
   CIRISHolon's part 6.2 forbids such a read before the freeze, and the copy I made shows none. **Fix:** one sentence,
   "if the ledger made before the freeze lists a file that reads a state, chart or per-position file of seeds 1 to 5,
   the freeze is not asked and the file goes to the research lead".
3. **R7h and R7c do not name which units carry the planted channel, and R7h has no seed.** Section 6's list of seeds
   stops at R7g. Any choice convicts (formed above), so no verdict moves; two teams print different gate numbers.
   **Fix:** "the units `default_rng(20261224 + 75).choice(768, k, replace=False)`" for R7h (and the same with `+ 73`
   for R7c).

## Numbers and whether a second team could run it

Each number I stood on has its source in the plan, and the ones I formed (the class counts, the tensor counts) came out
as stated. A second team can run it from this text with the exporter options of section 9; nit 3 changes printed gate
numbers, not answers.

## What I did not check

I did not form R5d, R6c, R8d, C1, C3, C5, C6 or S1 on made data (they need the exporter or a model's read-out; reads 4
and 5 formed R7f's read-out). I did not recompute the simulations or open the cited papers. The clone is shallow, so I
ran no history check.
