# BEATQ-1, independent read 6 of the mend (PROCESS.md, a registration's life, step 5)

Plan read: `experiments/kindscope/PREREG_BEATQ1.md` at 120043660434b49fabbf625ec9d5de217ef26267, whole. Also read:
read 5 and read 4 whole, the diff of this text against draft 6, the Mend 6 table, `PROCESS.md`, the context file
(with its section "What CIRISHolon has read since round 2"), and CIRISHolon's `beat.rs` (start spreads), `train.rs`
(`score`, `run`) and `data.rs` (the draw range), read only. I had not seen the plan before and wrote none of its
reviews or reads. One pass. The plan was not edited. No weights file and no export was opened. I read the header and
summary lines of `/home/user/runs/kn/place.txt` to check what section 0's KP line names.

**Verdict: fix first.** Every point of read 5 is answered by a change I can find in the text (table below). No mend
moved a bar, changed a chance, dropped an answer or removed a gate: the stake block is the same, and the mend added
words only to C3b, C4, R5d, R6a, section 0, the opening of section 6 and section 9. One point blocks a freeze: a
sentence of section 8 is now contradicted by section 0 and by a file on disk. The fix is two sentences.

## Read 5's points, against this text

| read 5 | where answered | holds |
|---|---|---|
| 1. C4's FAR plant changes nothing | C4, line 597: the mention letter is read at j + 1, bits and bin moved | yes. Any reading of "its label and name" moves the bits, so `d_s ≠ 0` (read 5 formed 1.0e-3 on one reading, the mend 0.0138 and 0.0507 on another) |
| 2. Section 0 out of date | lines 152 to 168: the ten scores, the paired difference, the other totals, both exploring files | yes, apart from item 1 below |
| 3. AGREE's C4 on the pair | line 578: on R7g's made sets before the staked run | yes |
| 4. manifest `seed` | line 738, section 9's needs | yes |
| 5a. C3b row 127 | line 596, rows 0 to 126 | yes |
| 5b. H lists | line 604 (R6a), lines 704 to 706 | yes |
| 5c. `beatq1_b.py` | line 706 to 707 | yes; the stake block is untouched |
| 5d. R5d's (b) slot | line 603 | yes |

## What I ran

- `check_stake.py` (CIRIS_STUDY at the pin): `serves yes`; `rules yes 6 rules with 24 answers`; exit 0.
- `Audit/prereview_check.py` (under `slot`): `PASSED`; notes on the branch blocks only.
- `study.py check study/forward/beat.quality/records`: 21 records, 18 hold, 3 pending, 0 fail.
- Made data under `slot` (numpy, f32 weights cast to f64, a start drawn as `beat.rs` draws it: `fc` normal 0.02,
  `proj` normal `0.02 / √15`, `default_rng(20261224 + 73)`):

| gate | what was formed | read |
|---|---|---|
| R7c null | 200 draws, every element of `fc` and `proj` permuted | 95th percentile of `|channel|` 0.0675, under 0.1: green |
| R7c fault | out-share taken from `fc` | 95th percentile 1.0: caught |
| R7c plant | 76 units, rows and columns × 3 | 0.9869, over 0.3 (paper 0.985): green |
| R7d | mean channel of ten made starts | 0.0263, within ±0.1: green |
| R8a | binomial bound, 20 draws at 0.95 | `P(X < 15) = 0.00033`, as stated |

- From the code: the trainer's score (`train.rs` `score`, `run`) sums f32 log-probabilities in f64, so C3's `2e-6`
  term for f32 rounding stands; `proj` starts at `0.02 / √15`, not zero, so no start's out-share is `0 / 0` and R7c,
  R7d and CHANNEL read finite numbers on the starts; the draw range is `[0, len − 516)`, as section 3.2 states.

## Still open, ranked

### 1. Section 8 says nothing is printed on the exploring pair before the freeze (blocks a freeze)

Where: section 8, row G-SECOND-READ (line 671): "nothing is printed on the exploring pair before the freeze". Section 0
(lines 161 to 164) now records arm (a) at seed 9, 1.6379, printed by CIRISHolon's side, and lists "bits by place (KP)"
without its domain. KP is a read of the exploring pair: `/home/user/runs/kn/place.txt` (lane/kn 90236eef) gives bits
in places 1 to 8, 9 to 32, 33 to 64 and 65 to 128 of arms (a) and (b) at seed 9, from the weights files whose sha256 it
names, and on its header line the total of arm (b) at seed 9, 1.6734. So the pair has been printed on, by the other
side, and section 0 says it was seen. A freeze commit changes only the status lines, so a frozen text would carry a
sentence its own section 0 contradicts. Nothing staked reads seed 9, so no answer moves; the fault is in the record of
what was looked at, which is the thing section 0 exists to hold.

**Fix:** section 8, G-SECOND-READ: "seeds 1 to 5 opened once by the staked run; reads counted in a log; no instrument of
this side prints on the exploring pair before the freeze; the totals and bits by place CIRISHolon's side printed on it
are listed in section 0". Section 0, the KP line: "bits by place (KP) of arms (a) and (b) at seed 9, the exploring
pair (`/home/user/runs/kn/place.txt`, lane/kn 90236eef)", and arm (b) at seed 9, 1.6734, if the writer saw it, or the
sentence that the file's header holds it and was not read by the writer.

### 2. C4 serves CALNULL with no CALNULL clause (nit; a freeze can carry it)

Where: C4, line 597. The criterion reads `d_s` of paired rules and the plant list has one plant a paired rule; CALNULL
is not paired. Red C4 voids CALNULL by both maps, so the answer is fixed; the reason is unstated. **Fix:** "CALNULL
through CAL's floor and null, which it shares".

### 3. "its label and name" in C4's FAR plant (nit; a freeze can carry it)

Where: C4, line 597. Read as "the letter keeps its own label and name" (the parenthesis "no letter is dropped" says so)
or as "the label found at j + 1", the plant convicts either way, since the bits move. **Fix:** "keeping its own label
and name".

## Degenerate cases

All `d_s` zero (LEVEL by the `SE = 0` sentence, lines 264 to 272); all equal and not zero (the side of `m`); NaN or
infinity in any value a rule reads (`-VOID`, checked before the branch on `SE`); a refused file (C1 red, or under five
pairs: `-VOID`); CALNULL's counts 0, 1 to 9 and 10, `ECE` equal to its percentile (not over), `ECE` between `N̄` and
the percentile (G-RULE's P-CALNULL-BETWEEN). One answer for each rule in each. The rules' `-VOID` lists and section 6's
"serves" column agree.

## Numbers and whether a second team could run it

Each number I stood on has its source in the plan, and the ones I formed came out as stated. A second team can run it
from this text with the exporter options of section 9.

## What I did not check

I did not form R5a, R5b, R5d, R6b, R6c, R7e, R7h, R8c, R8d, C1, C3, C5, C6, G-RULE or S1 on made data in this read (reads
3 to 5 and mends 5 and 6 formed several). I did not form C4's FAR plant again. I did not recompute the simulations or
open the cited papers. The clone is shallow, so I ran no history check.
