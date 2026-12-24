# BEATQ-1 review: the relational lens (step 4, Attack)

Plan read: `experiments/kindscope/PREREG_BEATQ1.md` at 276edfd6d121dc0a5f94b6d72b366c98d9fd81d1, whole. Also read:
issue 45's section (`study/forward/beat.quality/issues/RATCHET_45.md`, the eight rows and the claim),
`experiments/kindscope/MISFITS.md` whole, CIRISHolon `conformance/gravity/MISFITS.md` lines 94 to 98,
`study/milestones/REASONING_TIER.md` lines 15 to 45 and 121, `experiments/kindscope/origin_raw.json`,
`ORIGIN1_RESULTS.md` lines 1 to 15, `origin_measure.py` (POS and the centring), CIRISHolon `holon-reason-train/src/beat.rs`
(the turn and `tensors`). One pass. The plan was not edited.

What I checked and found right: `prereview_check.py` prints PASSED and `check_stake.py` prints serves yes, rules yes
(6 rules, 24 answers). P(|t4| > 2) = 0.1161, the family 0.46, p/(n+p) = 0.1935, exp(-0.3172) = 0.728 are right. ORIGIN-1's
G1 fired on 9 of 12 models by `origin_raw.json` (gradcheck at or over 0.01: byteshuf.s1, full.s1, full.s2, full_wide.s1,
noise.s1, noise.s2, unigram.s1, unigram.s2, wordshuf.s1); the plan's 9 is right and the results prose's 7 is not. The
starts' CKA among the 12 inits is 0.7388 to 0.9452 and full.s1 against full.s2 is 0.8933, as the plan says. The tensor
counts of R7e (25 and 64) and the feed-forward sets of (b) (1, 3, 6, 8, 11, 13) match beat.rs; (a)'s position table is
256 x 64 and (b)'s 256 x 192, as section 3.3 says (the context file's "wpe (256 x 64)" is (a)'s only). The milestone is
quoted exactly (lines 30 to 31, 33, 38) and is not cited for more than it carries. ORIGIN-1 is called VOID as frozen at
every value the plan cites.

## Holes

1. **The plants that back a LEVEL answer are built where the rule reads them (H-PLANT-BY-CONSTRUCTION, not named),
   and section 8 overstates M-PLANT-OBS.** Where: section 8, row M-PLANT-OBS (line 483); section 2, H-POWER (lines 209
   to 210); section 10 (lines 554 to 565) and the prereview plants (lines 576 to 629). The prereview plants for AGREE,
   CHANNEL and CAL are `t` values entered at the rule step ("the made per-model values enter the rule step"); FAR's and
   MEM's add `δ` to the bits in the output files, the very numbers `F` and `M` are formed from; R6b replaces the target
   probability on T, again where `M` reads. Each recovers its answer by construction. Section 8 says the gates "plant on
   F2's own files: R5c, R6b, R7a, R7c, R8a, R8b": R5c is a made target file, R7a is an identity check (no carried label),
   and none of the six plants an arm difference. Five of the six rules expect LEVEL; M-PLANT-OBS forbids reporting
   absence until a plant on this carrier has fired. Fix: for each paired rule, one plant one state below its read that
   passes through the rest of the pipeline on the exploring pair's real files. FAR, CAL: add a planted direction to
   stage 15 of (a)'s copies (at second-mention letters for FAR; a scale before `ln_f` will not do, since `ln_f` removes it)
   and push it through the instrument's own read-out (the one R7f builds) to new log-probabilities. AGREE: ten made
   "models" from the exploring stage-15 sets with a seeded shared component of chosen size in (a)'s five and not (b)'s,
   run through CKA and the jackknife. CHANNEL: plant a channel of chosen size in (a)'s copies of the exploring weights.
   Each must return A-MORE, its mirror A-LESS, and no plant LEVEL. Rewrite section 8's row to name which gates are unit
   tests and which plant a carried difference. **Blocks the freeze.**

2. **Row 7's reader is not the model's read-out, and the relational row says it is.** Where: section 4, row "which
   reader" (line 402); section 3.3 (lines 314 to 317). CKA is taken on stage 15, "before its norm". The read-out applies
   `ln_f` (a per-row normalisation) before `wte`; linear CKA is not invariant to per-row scaling, so row norms that the
   read-out throws away (they grow with position and differ by byte) weigh in CKA. The 800 rows also stack two positions
   (63 and 127), and the centring is over all 800 (`origin_measure.py` line 62), so the between-position difference stays
   in the kernel for every model, start or trained. Fix: state the reader exactly in section 4 ("a fixed formula on the
   pre-norm stream, not the model's reader"), stake CKA on the stream after `ln_f` (what `wte` reads) or say why not, and
   print beside it CKA centred within each position and per position. **Blocks the freeze** (a relational row answered
   wrongly).

3. **Between-seed agreement is a property of the set of seeds, and nothing exercises it on trained states before the
   staked run.** Where: section 6 opening (lines 423 to 425), AGREE's gates R7a, R7b, R7f (lines 439 to 441), section 3.3
   (lines 327 to 331). The exploring pair is one seed of each arm, so no gate ever forms a CKA between two trained seeds of
   one arm, and the jackknife over ten pairs is checked on made numbers (P-AGREE at the rule step) and on a simulation
   whose noise model (u_i + u_j + e_ij, four settings, one at 0.115 against a bar of 0.1161) is not read from data. The
   relevant null is also not the one section 3.3 frames: two models reading the same windows share the input's byte and
   position structure, which is why ORIGIN-1's inits agree at 0.74 to 0.95 (VOID as frozen) against an isotropic floor of
   0.1935. Fix: hole 1's made-model plant for AGREE covers the pipeline; name A0 and B0 as AGREE's null in the text and
   keep 0.1935 as R7b's formula check only; add a jackknife setting with one outlying seed to the simulation and print
   the rate. Does not block the freeze once hole 1's AGREE plant is in.

4. **MEM may be foregone (H-POWER): its resolution is unread and can be read before the freeze.** Where: section 3.2
   (lines 296 to 299), runs (line 182). Each T window was seen once among 3,072,000 predictions at a cosine-decayed rate;
   the gap expected is small, and the plan gives no size it could see. It also uses 8,000 of the 24,000 draws. The
   exploring pair is allowed to be looked at. Fix: run MEM's instrument on the exploring pair before the freeze, put its
   `M` for each arm and its window-sampling standard error in section 0 as looked at, and use all 24,000 draws (about
   32 minutes a model, under an hour). If the window error is larger than any gap the pair shows, say MEM-LEVEL is near
   foregone in the stake's chance and its label. Also, line 279 "each was drawn once" is not exact: about 27 % of draws
   share bytes with another draw (1 - 0.728); print the count of T windows with an overlap and `M` without them.
   **Blocks the freeze** (cheap: one export pair already owed for the gates).

5. **Section 0 calls the turn orthogonal; the turn carries learned scales.** Where: lines 57 to 59 and 316 to 317.
   beat.rs line 42: the turn is `x'[g'] = s_(g') x[g]`, a permutation times a diagonal of three learned scales, which is
   not orthogonal unless the scales are equal in size. CKA is invariant to the permutation, not to the scales. It bites
   only on stage 11 and the cross-arm values, which are printed, not staked. Fix: say "invariant to the permutation; the
   group scales are part of the state and are not removed". Label: the sentence is proved for a permutation only; as
   written it rounds up. Does not block.

6. **A LEVEL sentence states more than was seen.** Where: line 208 to 209 and line 411. "No difference larger than
   about 1.3 sd is seen at five seeds" turns a power figure into an observation, with `sd` itself read from five seeds.
   Fix: "the mean difference lies within twice its standard error; a true difference of 1.3 sd would be found with
   chance 0.80 if the seeds' differences are normal". Does not block.

7. **Five-seed `t` assumes normal differences; print the distribution-free reading.** Where: section 2 (lines 186 to
   194), section 3.1's label-shuffle null (line 270). The label-shuffle null tests `F_X` on one model, not `d_s`; the paired
   rule has no permutation null (M-BASE-RATE-OMITTED asks for one beside each reading). With five pairs the sign-flip null
   has 32 patterns and its smallest two-sided p is 1/16 = 0.0625. Fix: print the exact sign-flip p beside every `t`, and
   say that no distribution-free reading at five seeds can fall under 0.0625. Does not block.

8. **The arm difference is three changes at once; name them where the answers are worded.** Where: section 2 (lines
   156 to 159), section 3.2 and 3.4. (a) against (b) changes sharing, the turn with scales, and the count of numbers
   (1,100,035 against 3,201,024). MEM is the rule most open to capacity, and CHANNEL compares two shared sets (each
   trained by the sum of three uses) with six unshared ones. M-ONE-MODEL-DELTA is met by "(a) beyond arm (b)"; add one
   line under each of MEM and CHANNEL that a difference cannot be put on the turn, the sharing or the size apart (arm
   (e) is the run that separates the first two). Does not block.

9. **The window is a fresh reader; say so in the relational row.** Where: section 4, row "which reader" (line 402), and
   section 3.1. Every 128-byte window is read from an empty context; nothing is carried between windows. Row 5's "far"
   is then at most 127 bytes back. Section 9 already says a second mention is one kind of far context; put the 127-byte
   reach in row 2's answer. Does not block.

10. **Tie every export to its arm and seed for every rule, not only CHANNEL.** Where: gate C1 (line 432), R7e (line
    447). C3 catches a duplicated or swapped model on `score400` (the trainer's scores differ), but the stride, T and H
    exports are separate runs tied only by the manifest's weights sha "equals the weights file's" without saying which
    file. A blind LEVEL is one wrong path away. Fix: C1 checks each manifest's arm and seed against its directory, its
    weights sha against the canonical `<arm>.s<seed>` file, the tensor count against the arm (R7e's check), and that the
    20 weights shas are distinct. Plant: (a)'s stride export placed in (b)'s directory. Does not block.

11. **Small label and source points.** Line 401, relational row 1, labels a property of the design "measured"; it is
    by construction, not a measurement. Line 433 "the byte table reads 4.44" has no source; the nearest number on record
    is ORIGIN-1's byteshuf.s1 at 4.4411, a trained model of a VOID run, not a byte table: compute the byte table's bits on
    the scoring text or cite the right file. Section 3.4 line 361 groups (b)'s sets by frame place, which is printed only;
    keep it described, not read as a period. Does not block.

Misfits the plan does not name, checked: M-JOINT-PASS-REGION is not repeated (CALNULL-ALL-OVER's conjunction is shown
satisfiable on ten temperature-1.5 copies; no other rule stakes a conjunction). G-REBUILT-AFTER-REMOVAL does not apply
(nothing is removed), as section 8 says. H-PLANT-BY-CONSTRUCTION is repeated (hole 1). M-ONE-MODEL-DELTA, H-POWER,
M-BASE-RATE-OMITTED and M-TAG-AS-PROPERTY are named; the rule meets the letter of M-ONE-MODEL-DELTA and M-TAG-AS-PROPERTY,
H-POWER is met in arithmetic and not on the carrier (holes 1, 4), M-BASE-RATE-OMITTED lacks a null for the paired rule
(hole 7). The joint row (not measured, not claimed) holds as written.

## Verdict

**Fix first.** Holes 1, 2 and 4 block the freeze; each fix is cheap and runs on the exploring pair alone. The rest are
wording, labels and printed extras the mend can take in the same pass.
