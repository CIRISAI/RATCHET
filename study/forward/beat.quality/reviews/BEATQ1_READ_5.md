# BEATQ-1, independent read 5 of the mend (PROCESS.md, a registration's life, step 5)

Plan read: `experiments/kindscope/PREREG_BEATQ1.md` at 55f2cf4c0ec9a61ce29fe6c7d612e2b044c9553d, whole. Also read: the
three reviews, reads 1 to 4, the five mend tables, the diff of this text against draft 5, the FAR section of draft 1,
`PROCESS.md`, the context file, and CIRISHolon's `beat.rs`, `train.rs`, `logp.rs`, `armio.rs`, `stageset.rs` and
`examples/f2r.rs` (lane/kg, read only). I had not seen the plan before and wrote none of its reviews. One pass. The
plan was not edited. No weights file and no export was opened.

**Verdict: fix first.** No mend moved a bar, changed a chance, dropped an answer or removed a gate. Reads 1 to 4's
blocking points are answered in the text. Two points block a freeze. The first is a gate plant that cannot convict, in
the text since draft 1: by the plan's own sentence, the run does not start. The second is that section 0's list of what
was looked at is out of date. Each mend is one or two sentences.

## What I ran

- `check_stake.py`: `serves yes`; `rules yes 6 rules with 24 answers`; exit 0.
- `Audit/prereview_check.py` (under `slot`): `PASSED`; notes on the branch blocks only.
- `study.py check study/forward/beat.quality/records`: 21 records, 18 hold, 3 pending, 0 fail.
- Made data, two scripts under `slot` (the scoring text, made log-probabilities, made states and tables; no model):

| gate | what was formed | read |
|---|---|---|
| C4, FAR plant | section 3.1's `F` on the scoring text (339 names, 11,942 and 3,296 mentions, 664 cells, 12,468 letters), made f32 target column; the three-class map of 3.1 taken at j + 1 | 1,464,806 map entries move; `d_s = 0.0` exactly: **not caught** |
| R5c file 1 | f32 cost `1 + k` against `k` | `F - 1 = 2.7e-9`, green |
| R7a, R7b | 800 x 192 made sets, f64 | 0.0 and 2.2e-16 off one, green; uncentred 0.943, caught; floor mean 0.1931, green |
| R7g | made stage-15 sets, three spectra | A-MORE t = 26, 4.6, 4.3; swapped A-LESS; empty `SE = 0`, LEVEL: green |
| C2, R7f | f32 read-out as `beat.rs` and `logp.rs` compute it, made table and states, against f64 | row sums within 1.4e-6 of one; error at most 0.006 of R7f's bound at logit spreads 2 to 56 |
| R8a, R8b | made probabilities, 40-draw null | 19 of 20 under, 20 of 20 over, green; one-bin plant 0 of 20, caught |
| R8e | f32 rows shifted by `ln(1 - 2e-5)` | 51,200 short rows; the normalised draw returns everywhere; the unnormalised one nowhere: green, caught |

At a logit spread of 117 the made f32 read-out underflows to `-inf` and R7f's ratio is infinite. That spread is far
over what I expect of these models; no model was read.

## Still open, ranked

### 1. C4's FAR plant changes nothing in FAR (blocks a freeze)

Where: section 6, row C4, "FAR, the (b) slot's class map taken at index j + 1". The plan's classes are those of section
3.1 and of the sheet: inside a word, a word's start, other. `F` reads none of them: it reads names, first and second
mentions, and (name, bin) cells. With (a)'s files in both slots and the class map moved, every `d_s` is exactly zero
(made run above), so the plant is not caught. Section 6: "A gate that does not convict its plant is a missing test, and
the run does not start." A second team that reads "class map" as the mention labels gets a caught plant, so two teams
get two outcomes from one text. HOLES 9 quoted this plant and no read after it formed it.

**Fix:** "FAR, in the (b) slot each first- or second-mention letter at index j is read at index j + 1: its bits, its
label and name, and the bin of j + 1 (a letter at j = 128 dropped)". Formed on the made file: `|d_s| = 1.0e-3`, over
the 1e-12 floor.

### 2. Section 0 does not list what has been looked at (blocks a freeze)

Where: section 0, "Looked at before this plan, exactly", and section 9. The context file's last section (written 22:13
UTC, before mend 5 was committed at 22:21) gives the scores of seeds 1 to 5 of both arms on this machine: (a) 1.6291,
1.6245, 1.6221, 1.6259, 1.6486; (b) 1.6760, 1.6729, 1.6158, 1.6563, 1.6717. It says a plan lists them in its section 0.
The plan says seed 1 is "being trained again" and lists none of the five. It also says `arm_b.s9.1500.bin` does not
exist; it does (written 20:41 UTC). A freeze commit changes only the status lines, so a frozen text would state less
than was seen before its freeze.

**Fix:** add the ten scores to section 0 as looked at (totals only, no state read), with the sentence that no chance,
expected answer or bar was moved by them; update the sentence on the exploring pair. Add the other totals of that
section of the context file in one line that names it.

### 3. C4's AGREE floor has no data on the exploring pair (does not block; put it in the same mend)

Where: section 6, opening ("Every gate runs on the exploring pair (seed 9) and on made inputs before any read of seeds
1 to 5") and row C4. `G` is a mean over pairs of seeds, and the pair has one seed an arm, so there is no pair. A team
can run it on made seed sets or on the staked files alone. **Fix:** "before the staked run, AGREE's C4 runs on R7g's
made sets".

### 4. The manifest's seed is not on the list of needs (nit; a freeze can carry it)

Where: section 9, "What the plan needs from CIRISHolon's side", against C1 and section 3.5, which read `seed` from
`manifest.json`. The exporter as built (`f2r.rs`, `armio.rs` `Manifest`) writes `arm` and no `seed`; its `set` form
takes stride rules alone, in multiples of 32. **Fix:** name the `seed` member in section 9's needs.

### 5. The four nits of read 4 (nits; a freeze can carry them)

Mend 5 keeps them to move the text little. That is a reason of economy, not evidence that the holes are absent. Each is
still in the text: C3b's `o = +1` at row 127 reads index 129, outside the window (a team restricts the rows and the
answer does not change); no command writes the H lists and R6a does not compare them with the recomputed ones (S1 does
not see it); `rerun:` does not name `beatq1_b.py`; R5d's (b) slot does not say "on the same 2,000 windows". With items
1 and 2 open there is a mend anyway, and each of the four is a few words in it.

## Degenerate cases

All `d_s` zero (LEVEL by the `SE = 0` sentence); all equal and not zero (the side of `m`); NaN or infinity in a value a
rule reads (`-VOID`); a refused file (C1 red, or under five pairs: `-VOID`); CALNULL's counts 0, 1 to 9 and 10, and
`ECE` equal to its percentile (not over). One answer for each rule in each. The two maps of gates and rules agree.

## Numbers and whether a second team could run it

Each number I stood on has its source in the plan; the name, mention, cell and letter counts came out again from my own script. A second team can
run it from this text with the exporter options of section 9, apart from item 1 (the run starts or does not) and item 4.

## What I did not check

I did not form R5a, R5b, R5d, R6a to R6c, R7c to R7e, R7h, R8c, R8d, C1, C3, C3b, C5, C6, G-RULE or S1 on made data
(read 3 and mend 5 formed G-RULE's sets; read 4 and mend 5 formed R8c's). I did not recompute the simulations or open the cited
papers. The clone is shallow, so I ran no history check.
