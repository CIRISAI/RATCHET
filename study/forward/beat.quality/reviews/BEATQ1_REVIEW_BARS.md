# BEATQ-1, attack review: the numbers (PROCESS.md step 4)

Plan: experiments/kindscope/PREREG_BEATQ1.md at 276edfd6. Lens: every bar, tolerance, count, edge, seed count and
chance; where it comes from; whether it could have been chosen with a result in view. One pass. No model was run and
no weights or seeds 1 to 5 files were opened. I read the two texts the plan counts (text only), the ORIGIN-1 JSON,
CIRISHolon's REASON.md 6.2, beat.rs, data.rs, rng.rs, train.rs, f2.rs, the issue and READ.md (at c45fbe00).

Verdict: **fix first.** Four holes block the freeze (1 to 4). None needs a redraft.

## The two checkers

- `tools/study/check_stake.py` (CIRIS_STUDY at the pin): `serves yes`; `rules yes 6 rules with 24 answers, each with
  a chance or the reason there is none`; exit 0.
- `Audit/prereview_check.py`: `PASSED`; notes on the 7 branch blocks (outcome space not checked against prose) and 4
  unit numbers outside a numbers block (10 %, 3.3 GB, 52 MB, 79 MB); exit 0. It does not execute the made plants of
  section 10 or gate R5c, so it cannot see holes 1 and 2.

## What recomputed and matched

- Student t, 4 degrees: P(|t|>2) = 0.11612, side 0.05806; family 0.4605; expected 0.581; six rules 0.523.
- Power table (2,000,000 draws): 0.236, 0.545, 0.823, 0.958, 0.994; wrong side 0.0073, 0.0004, 0.00001; 1.30 sd gives
  0.803. 2 SE = 0.894 sd.
- Jackknife two-sided rates: 0.095, 0.114, 0.031, 0.116 (plan 0.094, 0.114, 0.032, 0.115). AGREE plant: G = 0.10,
  SE 0.007071, t 14.14. Paired plants: sd 0.7906 sigma, SE 0.35355 sigma, t 5.657.
- CKA floor 0.19355 (20 pairs simulated: 0.1938, spread 0.0013). Channel plant 0.98529. 295 u = 1.758e-5.
  H keep chance 0.7282, 109,777 candidates. 0.95^10 = 0.599. R8a's 0.0003 (0.00033).
- Tensor counts 25 and 64; numbers 1,100,035 and 3,201,024; feed-forward sets as listed.
- Text: 41,576 capitalised words, 339 names, 15,942 occurrences, Lily 3,021, Timmy 1,040, Tom 974, Ben 874; 15,503
  windows; classes 1,123,946 / 367,325 / 493,113 of 1,984,384; second mentions 3,296 (13,331 letters); first mentions
  11,995 (48,283) under the count's rule; 85 second mentions on 400 windows.
- Byte sizes: full logp 52.4 MB, two stages 78.6 MB, target-only 7.9 and 8.2 MB, total 3.34 GB.
- ORIGIN-1: 0.8933, 0.7137, 0.7618, starts' CKA 0.739 to 0.945, null 0.0631, plant 0.9853, void true, G1 on 9 of 12,
  1.6569 and 1.6509. Issue lines 25 and 82 to 87, milestone lines 30 to 31, 33 and 38, TORQUE_NOTES line 20, the
  paired terms of REASON.md 6.2 and the valid text's digest and length: all say what the plan says.
- Every rule's chances sum to 1.00 and every expected answer is among its rule's answers.

## Holes

### 1. FAR's made plant has the wrong sign (blocks)
Where: section 10, lines 558 to 559; the quantity at lines 248 to 249.
`F = sum w_k (b1 - b2)`. Adding delta to the bits of (a)'s second-mention letters gives `F_a - delta`, so
`d_s = F_a(planted) - F_b = -delta_s`, not `+delta_s`. P-FAR-UP, run through the instrument as written, reads
FAR-A-LESS. (MEM's construction has the right sign.)
Fix: subtract `delta_s` from the second-mention bits (arm (a) saves more), and say which of P-FAR-UP and P-FAR-DOWN
each construction is.

### 2. Gate R5c cannot read F = 1 within 1e-12 (blocks: it serves FAR)
Where: line 436.
With costs `1 + j/128` and `j/128`, `F = 1 + sum_k w_k (mean j1_k - mean j2_k) / 128`, because matching is by bins of
16 indices, not by index. It is 1 only if first and second mentions have equal mean index in every bin. In the scoring
text they do not: second minus first is 2.19 indices in bin 0, 1.27 in bin 1, 0.26 to 0.64 in bins 2 to 7; the
weighted difference is -0.422, so this cost gives F = 0.9967. Separately, the made file holds f32 log-probabilities,
whose rounding (about 6e-8 relative) is far above 1e-12.
Fix: make the planted cost depend on the bin alone (first `1 + k`, second `k`, k the bin), so matching gives 1 and the
unmatched form does not; set the tolerance from f32 rounding (for costs up to 9 bits, 2e-6), or hand the made bits to
the instrument in f64. Say also, under FAR, that a position effect inside a bin is left in F (second mentions sit later).

### 3. The sentence a LEVEL answer is to be reported with is false (blocks: it is a reporting rule)
Where: lines 206 to 210.
"no difference larger than about 1.3 sd is seen at five seeds". 1.30 sd is the true difference found with 80 %
chance; it is not a bound that a LEVEL result puts on the difference. LEVEL allows |m| up to 0.894 sd, and the 95 %
interval is `m +- 2.776 SE = m +- 1.24 sd`, which reaches 2.14 sd. The sample sd on 4 degrees is itself very loose.
AGREE has no `sd` of this kind and no power statement at all (section 2 says "for a paired rule").
Fix: report every answer with `m +- 2.776 SE` (for AGREE, `G` with the jackknife SE, labelled approximate), keep 1.30
sd only as the design's power, and simulate AGREE's power under the four noise structures of 3.3.

### 4. The forms and chances can still be chosen with the staked quantities of seed 9 in view (blocks)
Where: lines 111 to 113; lines 522 to 526 (items 3 and 4, "yours to make before the freeze"); items 2 (the bar).
The instruments print F, M, G, the channel, both ECE forms and stages 11 and 15 on the exploring pair before the
freeze. That is one seed's `d_s` of every staked quantity, while the plan leaves open gain against raw agreement,
every-outcome against top-choice calibration, and the bar, and nothing says the chances and expected answers are fixed.
The exploring weights do not exist yet (/home/user/runs/explore is empty), so the fix costs nothing now.
Fix: state that the quantities, forms, classes, bars, chances and expected answers are those of this commit plus the
mend made before any exploring output, and that the lead's choices in section 9 are taken before the instruments print
on the pair (or the pair prints gate numbers only until then). Any later change is listed with the value seen.

### 5. S1's 1e-8 needs f64 everywhere, and the sheet does not say it
Where: line 448; section 7.
`origin_measure.py` forms the channel and CKA on f32 arrays. On made matrices of the staked sizes, f32 against f64
differs by 1.1e-8 for the channel and 1.1e-7 for CKA: over the tolerance. "as origin_measure.py computes it" (line
354) invites the f32 form in one instrument.
Fix: the sheet says every array is cast to f64 before any arithmetic.

### 6. The run count and the exporter's cost
Where: lines 504 to 514 and 527.
The table's rows give 24 + 12 + 12 = **48** model runs, not 44 (more if T and H are separate exports). The minutes
(6.4, 123.6, 128.4; 4.31 h) and the 3.3 GB are right given 0.04 s a window, but 0.04 has no source. The record on this
machine suggests about twice that or more: /home/user/runs/eq/*/a.time less the trainer's own training seconds gives
30 s and 38 s for scoring 400 windows of arm (a) with start-up (0.076 and 0.096 s a window, loaded machine), and the
scout's 2.5 to 2.9 s a training step of 16 windows gives about 0.05 to 0.06 s a forward. At 0.08 the exports are about
8.6 core-hours; no single run passes an hour.
Fix: 48; time one export of the exploring pair and state the cost from it.

### 7. R7d's plant depends on a result nobody has read
Where: line 443.
"the trained weights offered as the starts" is caught only if F2's trained arms have a mean channel over 0.1. ORIGIN-1
read 0.71 to 0.76 on another shape; on a shared 1.1 M shape it is unread. If training makes no channel, the gate does
not convict, and "the run does not start" (line 425), so whether CHANNEL can be run turns on its own finding.
Fix: plant R7c's planted-channel weights (0.985) as the starts.

### 8. Two tolerances have no derivation
Where: lines 441 (R7f, 1e-3 nats) and 447 (R8c, 10 %). The 0.1 of R7c and R7d and the 3.0 of C5 cite ORIGIN-1's G3,
G4 and G2; R7c should say `|channel|` in its null, as ORIGIN-1's does.
Fix: derive both (R7f from the f32 rounding of the read-out; R8c from the standard error of a mean of 200 draws plus the
normal approximation's error), and state the seeds of the made sets of R7a, R7b, R7c and R8a.

### 9. Row 6's dictionary control carries no gap
Where: lines 304 to 307 against issue line 83.
D1 as REASON.md 6.2 stakes it reads scoring-window bits by class for one seed. It reads no training-against-held-out
gap, so the printed row is not the control for MEM's quantity.
Fix: say so, or ask CIRISHolon's side for D1's gap files and name it as owed.

### 10. Small
- Line 118: the scoring text's digest ends `...1d10d7144`, not `...7d10d7144` (checked with sha256sum and data.rs).
- Lines 121 to 123 and 243 to 245: under section 3.1's own rule the text gives **11,942** first mentions (48,075
  letters) and 53 mentions that are neither. The text was counted already; state these.
- Line 55 and line 317: the turn is a permutation followed by a learned scale a group (beat.rs, `nx = sc[g2] * mid`).
  CKA ignores the permutation, not unequal scales. Say "the turn's permutation".

## What was not checked
The exporter does not exist yet, so C1 to C3 and the file formats are unread against code. The CAL null and E0 were not
run. Cited papers were not opened. The shallow clone: no history check.
