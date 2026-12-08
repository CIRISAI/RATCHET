# ORIGIN-1: where a structure in a trained network comes from (preregistration)

Frozen 2026-12-08, before any staked model is trained and before the scoring text is read. Processor only.

misfits: M-PLANT-OBS, M-ONE-MODEL-DELTA

plants: the four gates under Gates must hold on the staked run, or the run is VOID.

## Why

de Jong, Meigel and Rulands (Nature Communications 17:12245, 2026) show that training makes "channels" in a network's
weights (a unit's share of incoming weight correlated with its share of outgoing weight) and argue from the training
dynamics that this happens independently of the data. GoldWorm's weights show the signature (+0.56 to +0.80 by block
against a shuffled-weight 95th percentile of 0.07). If structure can come from training itself, every kindscope
reading, and above all the owed two-model comparison, has to say which of its structure came from the data. This
stake builds the instrument that says so and runs it once.

## The instrument

`origin_sources.json` declares the source theories as training conditions, a LADDER in which each rung keeps one
more kind of structure in the data than the one before:

| rung | condition | keeps |
|---|---|---|
| 0 | init | nothing: the starting weights, not trained |
| 1 | noise | training itself: bytes uniform and independent |
| 2 | unigram | how often each byte occurs |
| 3 | byteshuf | which bytes occur together in a 129-byte window |
| 4 | wordshuf | words, spelled right, in a random order |
| 5 | full | the stories as they are |

and one side condition, `full_wide`: the stories from starting weights four times as spread (the paper predicts
weaker channels). Two seeds per trained condition (1, 2). The taxonomy is open: a new theory is a new entry, and the
measures and the crediting rule do not change.

- **Training** (`origin_train.py`): GoldWorm v6's architecture (6 blocks, width 192, tied output table), GPT-2-style
  start (std 0.02, residual writes 0.02/√12), AdamW (lr 3e-3, warm-up 100, cosine, β 0.9/0.95, weight decay 0.1 on
  matrices, clip 1.0), 1500 steps of 16 windows of 128 bytes, one thread per model, on the kindscope engine's exact
  gradient. Training text: `TinyStories-valid.txt` (19,447,282 bytes, sha256 `94e43181…cb38b4`), the file GoldWorm
  was trained on. Every staked model runs the gradient check (`--gradcheck`).
- **Measures** (`origin_measure.py`), on every model and on every start: `w_channel` (the paper's correlation over
  MLP hidden units, mean over blocks), `w_channel_b0` (first block), `w_resid` (how much each state dimension is
  written against how much it is read), `a_dim` and `a_top` (participation ratio and top share of the state after step
  12 at positions 63 and 127), bits per byte; and the linear CKA between every two models' states on the same 400
  windows. The published GoldWorm is measured beside them as a reference.
- **Crediting a structure** (`origin_report.py`): per measure, the condition means over seeds; the full gain = full −
  init; the seed spread = the largest difference between two seeds of one trained condition. A structure is MADE BY
  TRAINING when |full gain| > 2 × spread; otherwise it is credited to `init` if init is within 2 × spread of full, and
  is `not resolved` if not. A structure made by training is credited to the first rung whose gain has the full gain's
  sign and at least half its size.
- **Agreement**: CKA between the two full seeds, and for each lower rung the mean CKA between a full model and that
  rung's models.

## What had been looked at when this was frozen

One model of `full` trained 120 steps (seed 9), and one each of `noise`, `byteshuf`, `full` trained 300 steps (seed
9), measured on 200 windows of the training file: w_channel full 0.885, byteshuf 0.624, noise 0.274, starts −0.02 to
0.02; w_resid full 0.503, noise 0.386; a_top full 0.278, noise 0.889, starts 0.33 to 0.38; CKA between starts 0.76 to
0.93, full against noise 0.02, full against byteshuf 0.01, full against the published GoldWorm 0.52; full 2.91 bits
per byte. The planted channel structure read 0.985; the shuffled-weight null's 95th percentile was 0.071. The staked
seeds (1, 2), the staked step count and the scoring text were not used.

## Data

Scoring text: bytes 80,000,000 to 81,999,999 of `TinyStories-train.txt` (dataset `roneneldan/TinyStories`, revision
`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`), sha256
`325732e6a1c58f4ddb8df8ce5e7243a6b49adb2cef6c8b35aa3caee1d10d7144`, never read before. 400 windows drawn with seed
20261208.

## Gates (the run is VOID if one fails)

- **G1** every staked model's gradient check: worst relative error below 0.01.
- **G2** both full models below 3.0 bits per byte on the scoring text (unigram is 4.44): the models learned.
- **G3** the planted channel structure reads at least 0.3, and the shuffled-weight null's 95th percentile is below 0.1.
- **G4** the starts' mean w_channel is within ±0.1 of zero.

## Lines

- **L1** training makes channels: w_channel's full gain is at least 0.2 and it is not credited to init or "not
  resolved".
- **L2** the paper transfers: w_channel is credited to `noise` (training itself).
- **L3** w_channel is credited to `noise` or `unigram`: no more than byte frequencies is needed.
- **L4** the paper's start-spread prediction: full_wide's w_channel is at least 0.1 below full's.
- **L5** w_resid is credited below `full`: the order of words is not needed for it.
- **L6** a_top is credited to `init`, `noise` or `unigram`.
- **L7** most agreement comes from the data: (CKA full–full − mean CKA full–noise) ≥ half of CKA full–full.
- **L8** most of that agreement is reached with words alone: mean CKA full–wordshuf ≥ 0.8 × CKA full–full.
- **L9** the published GoldWorm's w_channel is within ±0.15 of the full mean.

## Odds, stated before the run

| line | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 |
|---|---|---|---|---|---|---|---|---|---|
| odds it holds | 0.95 | 0.30 | 0.45 | 0.50 | 0.70 | 0.50 | 0.80 | 0.35 | 0.25 |

## Limits

One architecture, one recipe, 1500 steps (GoldWorm's authors trained 8000), two seeds (the spread is a two-point
estimate), one text family. A credit is to the first rung that already makes half of a structure, not a proof that
the rung is its only source. Two seeds per condition are named before the run; more seeds can be added as a later
stake.

## Files

`origin_sources.json` `cd3146c1…`, `origin_train.py` `db5d026f…`, `origin_measure.py` `39754f3f…`,
`origin_report.py` `ead3a4f2…` (full digests in `PREREG_ORIGIN1.sha256`).
