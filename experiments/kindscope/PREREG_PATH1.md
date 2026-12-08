# PATH-1: how narrow is one token's path, and can it be predicted before it is computed? (preregistration)

Frozen 2026-12-08, before the scoring text is read. Processor only.

misfits: M-PLANT-OBS, KS-DIRECT-ONLY

## Why

The idea under test (Eric's): weights are paths computed in advance; if the path one token actually takes is narrow
and can be found cheaply, inference can compute that path live instead of reading every weight. On a phone, reading
weights is the cost (decode is limited by memory bandwidth), so a narrow, predictable path is a direct saving. This
stake measures the first two things the idea needs, on GoldWorm v6, where every write is instrumented. Whether a compact
core shape can GENERATE the path is a later stake.

## Definitions

- **The token.** A window of 128 bytes; its last position is the token being produced. A phone computes only that
  position per token (earlier positions are cached), so a path is taken at that position only: the MLP hidden units
  (4,608 over the six blocks) and the attention heads (24) whose outputs are kept there. Everything else at that
  position is zeroed; earlier positions are as in the full run.
- **The cost of a path**: KL(full ‖ path) over the next byte. **Width**: the smallest fraction on the grid 0.01, 0.02,
  0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0 whose cost is at most 0.01 nats (1.0 if none).
- **Oracle path**: units ranked by |gelu(a_n)| × ‖W_proj[:, n]‖ in the full run, over all blocks together. Heads, on
  their own, ranked by the norm of what each writes at that position (all MLP units kept).
- **Random path**: the same number of units drawn at random.
- **Predicted path**: per block, a rank-32 linear map from the normalised state ENTERING the block (available before
  any of the block's weights are read) to |gelu(a)| of its MLP, fitted by reduced-rank least squares on 2,000 windows
  of the FIT text; units ranked by its output (clipped at zero) × ‖W_proj[:, n]‖.
- **Bytes read per token**, counted in parameters: attention read in full (Q, K, V and output, 4·192² per block), the
  MLP read for the predicted path's units only (rows of fc and columns of proj), the predictor (6 × (193·32 +
  32·768)), and the output table, against the full model's 2.70 M.

`path1.py` computes everything; `path1_report.py` scores it.

## What had been looked at when this was frozen

Four positions of the validation file (smoke), then 100 positions of the validation file with the predictor fitted on
bytes 0–16M of the training file, at ranks 32 and 96 (no difference in widths; rank 96 recall 0.54 against 0.51 at
0.1). At rank 32: oracle width median 0.2 (quartiles 0.05 and 0.4), random 1.0, predicted 0.3 (80th percentile 0.6),
heads 13 of 24, recall at 0.2 of 0.58, bytes read 0.81 of the full model. The scoring text was not used.

## Data

FIT: bytes 0–16,000,000 of `TinyStories-train.txt` (revision `f54c09fd…`), already read. SCORE: bytes 82,000,000 to
83,999,999 of the same file, sha256 `9d118290dfd1deededdf41110dbbd4a5884d808e4bae6eb7f4d72596db3cff10`, never read
before; 400 windows drawn with seed 20261209 after the FIT windows.

## Gates (the run is VOID if one fails)

- **G1** the NumPy forward used here matches the kindscope engine's logits within 1e-4 on 20 scoring windows, and its
  last-position recomputation matches its own full pass within 1e-4.
- **G2** keeping every unit gives a cost of at most 1e-9 for all three path kinds at every position.

## Lines

- **W1** narrow: the oracle width's median is at most 0.25.
- **W2** narrower than chance: the random width's median is at least three times the oracle's.
- **W3** it varies by token: the oracle width's upper quartile is at least four times its lower quartile.
- **W4** heads: the median number of heads needed is at most 12 of 24.
- **P1** predictable: the predicted width's median is at most 1.5 times the oracle's.
- **P2** the predictor finds the oracle's units: at a fraction of 0.2, the median share of the oracle's units that the
  predicted path also keeps is at least 0.6.
- **A1** it pays on this model: with the predicted path at the 80th-percentile width, bytes read per token are at most
  0.6 of the full model's.

## Odds, stated before the run

| line | W1 | W2 | W3 | W4 | P1 | P2 | A1 |
|---|---|---|---|---|---|---|---|
| odds it holds | 0.70 | 0.90 | 0.70 | 0.40 | 0.50 | 0.40 | 0.15 |

## Limits

One small model (its attention is a third of its weights and is read in full here). Units are kept or dropped, not
regenerated. One predictor form. The 0.01-nat bar is per token, not over a generated sequence. A narrow path that is
expensive to find does not by itself make anything faster.
