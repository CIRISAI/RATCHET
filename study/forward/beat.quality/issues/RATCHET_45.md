# RATCHET issue 45: Does training on the beat change what a model learns? F2 and how to judge reasoning quality

The issue's body as it stood on 2026-12-24, copied whole (https://github.com/CIRISAI/RATCHET/issues/45).

Branch: `forward/reason-tier` (CIRISHolon). Brief: `engine/kernel/briefs/REASON.md`, part 6.1. Code: `engine/crates/holon-reason-train/`.
Follows RATCHET #43 (does Plato's Key have a 15-step period that mirrors the walk).

## The idea in one paragraph

The walk's cycle is fifteen steps: a frame of five, three frames with the three directions turned one place (`StraightLine.lean`, `step2_three_frames_one_beat`). The theory is that reasoning is a tier like the fluid tier: a closed view that its consumer carries, and a language model is a consumer that uses it directly. Published weights were trained with no such structure in view. F2 trains fresh weights with the beat built into the architecture and asks whether that shape pays.

## F2: four arms, same recipe, same windows

Recipe: RATCHET's ORIGIN-1, unchanged (1,500 steps, 16 windows of 128 bytes, one thread, exact reverse pass). Width 192, bytes in and out. For one seed all four arms see identical training windows.

| arm | what it is | numbers |
|---|---|---|
| (a) the beat | 15 writes in three frames of five (attention, feed-forward, attention, feed-forward, attention). The stream is three groups of 64. At each frame's close the groups turn one place. The five writes of a frame share their weights across the three frames. | 1,100,035 |
| (b) plain | the same 15 writes with no groups, no turn, no sharing | 3,201,024 |
| (c) the paper's arm | (b) with the Three-Phase Transformer's in-place rotation by `θ + i·2π/3` (Abu Ayyash, arXiv 2604.14430) | 3,201,030 |
| (d) | (a) with that paper's angles added inside the groups | 1,100,041 |

Bar, written before the runs: five seeds an arm, differences taken seed by seed; (a) is under (b) by more than twice the standard error of the paired differences.

**Measured so far, one seed:** (a) 1.6291 bits a character, (b) 1.6760, on ORIGIN-1's scoring text. The plain v6 shape by the same script reads 1.6610 (ORIGIN-1's own two seeds: 1.6569 and 1.6509). Seeds 2 to 5 and arms (c), (d) are running.

**Measured on the published GoldWorm v6 weights:** a low-dimensional chart of the state is closed at the early and middle stages (defect 0.007 at stage 0 and 0.048 at stage 6 against 0.17 and 0.36 for the best of 200 random charts), an untrained control model shows it too, and laws of period 1, 3 and 15 read the same to three decimals. The published weights show no beat along the text at the stages read. That is the reason for training fresh.

## What "training" means on the kernel

The kernel's process is small and exact: a chart `c` of `3g` numbers; per sub-step `c ← b_j + E[byte] + A_j c` with five maps `j = 0..4`; at a frame's close the three groups turn; logits are `W c + w0`. It is hand-written WebAssembly, in the water cube's module, equal by bits to its Rust referee (789 of 789 pinned calls; 24 of 24 planted faults caught). "Training" is finding the tables `E`, `A`, `b`, `W`. There are three ways, and they are different things:

1. **Counting.** `E` and `W` from counts of bytes and byte pairs. No gradient, one pass, exact integers. This is the floor every other route has to beat.
2. **Fitting.** Given states to imitate (a teacher model's chart, or a planted process), every table is one least-squares solve, in closed form (the reader's sheet, `engine/kernel/reason/SHEET.md`). No gradient and no learning rate. On a planted process the fit returns the planted tables inside a derived bound, and the kernel run on the fitted tables predicts the bytes within 3.6e-6 bits of the planted process (bound 0.059). The error falls as the square root of the count of pairs, so quantity has a stated price.
3. **Descent.** The beat as a full architecture (attention and feed-forward writes), trained by gradient with an exact reverse pass. This is F2. The turn is a permutation, so its reverse pass is the inverse permutation, and a shared write's gradient is the sum over its three uses.

Theory A: sharing a frame's five writes across three frames gives each write three uses a step, so the same data moves each weight three times as often. That predicts (a) leads early in training and the lead narrows with more steps. Run owed: (a) against (b) at 1,500, 6,000 and 24,000 steps.

Theory B: the turn makes the three groups interchangeable, so the model cannot spend capacity on which group holds what. That predicts (a) beats an arm with sharing and no turn. Run owed: arm (e), (a) without the turn.

Theory C: the beat is the model's law only if it is trained in. Run owed: the reader's M4a on (a)'s weights against (b)'s: is the turned law named on (a) and not on (b).

## Quality or quantity?

Stated as a measurement: bits a character on held-out text at a fixed budget of training bytes, for different sources of those bytes. ORIGIN-1's recipe shows the model 1,500 × 16 × 128 = 3,072,000 bytes. Runs owed, all on arm (a) and arm (b), same budget:

- stories (TinyStories-valid, as now);
- a dictionary walked once (below);
- the same stories at a quarter of the budget and at four times it.

Quantity matters if the score keeps falling with budget on one source. Quality matters if two sources at one budget differ by more than the seeds' spread.

## A definition table and one walk of the dictionary

Two separate things are being asked:

- **The table alone** (no training): a byte model's "token definition table" is 256 rows. With counting only, it gives the byte and byte-pair floor. That number is the baseline in the brief's line M6.
- **A minimal walk of the dictionary as the training set:** every headword and its definition, each once. Each word type appears as a headword once, so spelling is seen evenly across the vocabulary, and usage frequency is not seen at all except inside definitions. The prediction: it teaches the inside of words (which bytes follow which) nearly as well as stories do, and teaches the order of words worse. Both halves are readable separately: score bytes inside a word and the first byte after a space, on the held-out stories.

Run owed (D1): arm (a) and (b) trained on a dictionary walk at the 3,072,000-byte budget against the same budget of stories, scored on stories, split into within-word and word-start bytes. A public-domain dictionary with a digest is needed; none is in the tree.

## Bytes, and UTF-8

GoldWorm, ORIGIN-1 and every arm of F2 are already byte models: 256 symbols, no tokenizer. Text is fed as its UTF-8 bytes. So the question is which byte scheme, for many languages at once.

**Plain UTF-8.** Works today with no change. Its cost is uneven: a Latin letter is 1 byte, Greek, Cyrillic, Hebrew and Arabic are 2, most Indic scripts and CJK are 3, and the rest are 4. A training set balanced by bytes is not balanced by characters, and a model's context of 256 bytes holds 256 English letters and 85 Chinese characters.

**A three-unit code (proposed).** Unicode's code space is 21 bits (U+0000 to U+10FFFF), and 21 = 3 × 7. Every character of every script is then exactly three units of 7 bits: 128 symbols, three places. Balance by character becomes balance by unit, for free. And a character is three units where a beat is three frames, so one character can be one beat with one unit read a frame. The cost: English text is three times as long.

**The comparison to run (U1):** one multilingual set balanced by characters across scripts (the same parallel text in several languages is the cleanest; a digest-pinned public source is needed), three arms on (a): UTF-8 bytes with one byte a frame; the three-unit code with one unit a frame; the three-unit code with one unit a beat. Scored in bits a character, per script, so the unevenness shows.

## How success is judged here: as reasoning quality

Bits a character says how well a model predicts text. It does not say whether the model reasons. For RATCHET the question is what the beat changes in the quality of what is learned, and each line below is a measurement with a control.

| question | the measurement | the control |
|---|---|---|
| Does it carry something the text does not give? | predict the state's chart from the last 16 bytes alone, from the chart alone, and from both (line M1a). On the published weights at stage 6: 0.57 from bytes, 0.025 from both | the same on an untrained model of the same shape, and on 200 random charts |
| Is what it carries used? | remove the chart and read the rise in bits a character (M2) | 200 random charts matched in size and share of variance |
| Does it hold a chain? | Plato's Key's own read: compose the keys across positions and stages and read how much of the chain survives (the post reports 99% on its models) | the untrained model; shuffled order |
| Is the beat the law it learned? | on (a)'s weights, the turned law against free maps at periods 1, 3 and 15 (M4a); the found turn's distance from a cube root of the identity | (b)'s weights; shuffles of the frames' order |
| Does it need far context? | bits a character split by how far back the needed information is: inside a word, at a word's start, and at a name's second mention in a story | the same split on (b) |
| Does it generalise or memorise? | the gap between training and held-out bits a character, at equal training bytes | (b), and a dictionary-trained arm scored on stories |
| Is it the same structure across seeds? | ORIGIN-1's own measures (the w-channel and the CKA matrix) between seeds of (a), against between seeds of (b) | ORIGIN-1's recorded values |
| Is it honest about what it does not know? | calibration: of the bytes given probability p, the share that occur | (b) |

The claim RATCHET would care about is not "lower bits". It is: a model trained on the beat holds a small closed chart that the text alone does not give, uses it, and that chart's law is the fifteen steps. Each clause has a line above, and each can fail on its own.

What is on record against the claim today: the published weights' chart shows no period 3 or 15 along the text, and an untrained model shows a closed chart too, so the chart read so far is consistent with the position clock alone. M2 and M4 on the published weights, and every line above on fresh weights, are owed.

## What is owed, as runs

| run | reads |
|---|---|
| F2, five seeds, four arms | the bar above |
| steps sweep | Theory A |
| arm (e), sharing without the turn | Theory B |
| M4a on (a)'s and (b)'s weights | Theory C |
| budget and source sweep | quality against quantity |
| D1, the dictionary walk | what a definition table and one walk give |
| U1, UTF-8 against the three-unit code | multilingual balance |
| the kernel's own process fitted to (a)'s chart | how much of (a) the 15-step kernel process alone carries (the brief's M6) |

Credits: RATCHET's ORIGIN-1 (the training script and engine, copied by digest at `8e3ae80`); Abu Ayyash, "Three-Phase Transformer", arXiv 2604.14430; GoldWorm v6.


The engineering side of the same work (how the kernel, gates and arms are judged) is at https://github.com/CIRISAI/CIRISHolon/issues/537.


---
_Generated by [Claude Code](https://claude.ai/code)_