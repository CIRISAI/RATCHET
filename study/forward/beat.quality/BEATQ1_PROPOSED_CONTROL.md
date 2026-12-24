# BEATQ-1: a known-answer control on the counted table (proposed to the research lead; not in the plan)

A proposal for the research lead to rule on. The plan `experiments/kindscope/PREREG_BEATQ1.md` (mend 5) does not
mention it, and nothing below changes a rule, an answer, a chance, a bar or an expected answer of it. If the lead takes
it, it enters the plan by a mend, as gates; the table's own reads are gates and carry no staked answer.

## What the table is, and why it can serve

CIRISHolon's line KN (brief part 6.3; lane/kn at 90236eef; `/home/user/runs/kn/score.txt`): tables of byte counts read
with back-off (Cleary and Witten 1984; Witten and Bell 1991), counted on the first 3,072,000 bytes of TinyStories-valid,
*measured* on ORIGIN-1's 400 scoring windows at 4.4619 to 1.4735 bits a character for 0 to 8 bytes of context (1.6231 at
5). It is a real predictor with no seed, no weights and no state, and two of its properties hold by construction:
(i) its distribution at a byte depends on the `c` bytes before it and on its counts, and on nothing farther back;
(ii) every `(c + 1)`-gram of the text it was counted on is in its counts. Made data tests a rule step; a real predictor
whose answer is known before the run tests the pipeline end to end on output of the kind the rules read.

## What the table's answer is, rule by rule

| rule | the table's answer, and why | known in advance? |
|---|---|---|
| FAR | `F` itself is not zero by construction: first and second mentions of one name differ in the `c` bytes before them (a second mention follows "said", a full stop, and so on), and the table reads those. What is known is the effect of the earlier mention: when every earlier occurrence of the name ends more than `c` bytes before the mention's first letter, overwriting it leaves every bit of the table at that mention unchanged, so `F` read on the overwritten windows (labels from the original windows) equals `F` on the original, bit for bit | the ablation's effect, exactly (zero); `F`'s level, no |
| MEM | a table counted on exactly the bytes of one seed's 24,000 drawn windows holds that text up to its context, so its gap `M = b(H) − b(T)` on the plan's own T and H sets is positive; a table counted on as many bytes of windows disjoint from T has no such advantage on T. Paired, the first's `M` less the second's is positive in every pair | the sign, by construction; the size, no (printed) |
| CAL, CALNULL | not known. Back-off tables in sparse contexts give much mass to a byte seen once; whether that makes the table over-sure or under-sure on the scoring text, and by how much against its sampling null, is a reading, not a construction. The one calibration answer known in advance, a model judged on outcomes drawn from its own law, is already gate R8a on made data | no: printed as description only, if at all |
| AGREE, CHANNEL | the table has no stage-15 state and no feed-forward weights; the rules do not apply | not applicable |

## The gates each known answer would become, with their plants

- **K-FAR (serves FAR).** On the stride windows, the 5-byte table's target-only bits on the original windows (slot a)
  and on the same windows with each earlier occurrence that ends more than 8 bytes before the mention's first letter overwritten letter by letter with `x` (slot b), the
  mention labels taken from the original windows in both slots; tables of `c` = 4, 5, 6, 7, 8 as five made pairs.
  Green: every `d_s = 0` exactly, so the rule's `SE = 0` branch returns FAR-LEVEL; and a made far-context predictor (the
  same table mixed, at weight 0.5, with a copy rule that puts mass on the byte that followed the last occurrence of the
  current `c`-byte context earlier in the window) returns FAR-A-MORE in the same harness. The run prints how many second
  mentions qualify. Plant: the instrument reading the original files in both slots (the overwrite not applied): the copy
  predictor then reads FAR-LEVEL, and the gate is red.
- **K-MEM (serves MEM).** For the draw lists of seeds 9 to 13 (window streams only; no model of those seeds is trained
  or opened, and seeds 1 to 5 are not touched), slot a: a 5-byte table counted on the seed's 24,000 drawn windows; slot
  b: one counted on the next 24,000 kept H-rule candidates after the seed's H set (disjoint from T and H). Green: MEM-A-MORE;
  swapped, MEM-A-LESS. Plant: the T list of seed 10 read for the table of seed 9 (the SplitMix64 port given the wrong
  seed): the gap collapses toward zero and the rule does not return MEM-A-MORE.

## What CIRISHolon would export (the exchange layout: `manifest.json`, `win.u8`, `starts.u64`, target-only `.f32`)

1. The `c` = 4 to 8 tables' target-only log-probabilities on `stride:0:129:15503`, original windows; the same on the
   overwritten windows (a new option: windows given as bytes in a file, written by RATCHET's instrument by the stated
   rule, its sha256 in the manifest).
2. For seeds 9 to 13: the two 5-byte tables (counted on T; counted on the disjoint set), each scored on that seed's T and
   H windows, target-only. The manifest names the counted text by the draw list and its sha256 in place of a weights file.
3. Optionally, the 5-byte table's full log-probabilities on `score400`, for calibration printed as description.

## What it would cost

A counted table spends no multiply-adds: a look-up and a back-off per order per byte. The exports above are 10 stride
exports (about 19.8 million predictions), 20 T/H exports (about 61 million) and one `score400`: about 81 million
predictions and about 0.38 GB of files (target-only 7.9 MB a stride export and 12.3 MB a T or H export; 52 MB for the full
`score400` file). The cost a prediction is not on record for this export path; it is
timed on one export and stated before the run, and a run over an hour goes back to the lead first.

## What adding it does to the plan

One more mend (gates K-FAR and K-MEM in section 6 and in the `-VOID` lists of FAR and MEM, their plants in section 10,
the KN numbers listed in section 0 as looked at, the exports in section 9's list of needs, the copy predictor and the
overwrite rule in the sheet) and one more independent read before a freeze. It adds two ways for FAR and MEM to read
`-VOID` and no answer. Without it the plan stands as mend 5 leaves it, with its carried plants on F2's own files.
