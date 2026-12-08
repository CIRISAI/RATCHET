# PATH-2: PATH-1 on Qwen3.5-0.8B (preregistration)

Frozen 2026-12-08, before the scoring text is read. Processor only.

misfits: M-PLANT-OBS, KS-DIRECT-ONLY

## Why

PATH-1 found that one token's MLP path through GoldWorm is narrow (median 0.2 of units within 0.01 nats) but did not
pay in bytes. The phone engine's target is Qwen3.5-0.8B, so the same question is asked of it, with the same bars, so
the two models are compared on equal terms.

## Definitions

As in `PREREG_PATH1.md`, adapted to Qwen3.5-0.8B (revision `2fc06364…`, weights sha256 `04b1c301…4696`):
- A window of 64 tokens (Qwen's tokenizer); its last position is the token produced; earlier positions are cached (the
  linear-attention layers' conv inputs and recurrent states, the full-attention layers' keys and values).
- Units: the 24 × 3,584 MLP hidden units, scored |silu(g) u| × ‖W_down[:, n]‖, ranked over all layers together.
- Heads: 18 × 16 Gated DeltaNet heads and 6 × 8 full-attention heads (336), scored by the norm of what each writes at
  that position, kept as fractions on the same grid as units.
- Predictor: per layer, a rank-32 linear map from the normalised state entering the layer to |silu(g) u|, fitted by
  reduced-rank least squares over EVERY position of 200 FIT windows (PATH-1 used the last position of 2,000).
- Bytes read per token, in parameters, WITHOUT the output table (whose reduction is a separate plan item; the ratio
  with it is reported beside): attention projections in full (233.4 M), the MLP at the predicted path's 80th-percentile
  width (of 264.2 M), the predictor (3.5 M).

`path2.py` computes; `path2_report.py` scores.

## What had been looked at when this was frozen

Two smoke windows, then 24 windows of `TinyStories-valid.txt` with the predictor fitted on 60 windows of bytes 0–4M
of the training file: oracle width median 0.55 (quartiles 0.475 and 0.6), random 1.0, predicted 1.0 (80th percentile
1.0), heads 0.8, recall at 0.2 of 0.556, bytes 1.007 of the full model without the table; at 0.05 nats the oracle
median was 0.3 and the predicted 0.8. The scoring text was not used. Qwen's paths look much wider than GoldWorm's; the
bars are PATH-1's anyway, so the comparison is on the same terms.

## Data

FIT: bytes 0–4,000,000 of `TinyStories-train.txt` (revision `f54c09fd…`), already read. SCORE: bytes 84,000,000 to
85,999,999 of the same file, sha256 `32748999a60be84784e43ca20273a5171913daf52c725aa51049985a4b5f75e4`, never read
before; 120 windows drawn with seed 20261210 after the FIT windows.

## Gates (VOID if one fails)

- **G1** the NumPy forward matches the CAL-Q1 reference (Qwen's own implementation, CI run 48089694359) on its six
  texts: the same top-1 at every position, logits within 1e-3; its last-position recomputation from the caches matches
  its own full pass within 1e-3.
- **G2** keeping every unit gives a cost of at most 1e-6 at every position.

## Lines (PATH-1's bars)

- **W1** oracle width median ≤ 0.25. **W2** random median ≥ 3 × oracle. **W3** oracle q75 ≥ 4 × q25.
- **W4** heads needed, median ≤ 0.5 of them. **W5** (new) at 0.05 nats, oracle width median ≤ 0.3.
- **P1** predicted median ≤ 1.5 × oracle. **P2** recall at 0.2 ≥ 0.6.
- **A1** bytes read without the output table ≤ 0.6 of the full model's.

## Odds, stated before the run

| line | W1 | W2 | W3 | W4 | W5 | P1 | P2 | A1 |
|---|---|---|---|---|---|---|---|---|
| odds | 0.05 | 0.05 | 0.10 | 0.10 | 0.50 | 0.15 | 0.30 | 0.03 |

## Limits

One model, one text family (children's stories, far from the agent's work), 64-token windows, last position only,
units kept or dropped (no mean fill). Wide paths here say that skipping units at this bar does not pay; they do not
test generating weights (GEN-1, `OBJECT_DESIGN.md`).
