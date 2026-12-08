# ORIGIN-1: results

Staked run of `PREREG_ORIGIN1.md`: twelve models (five ladder conditions and `full_wide`, seeds 1 and 2), 1500 steps
each, measured on the frozen scoring text (bytes 80,000,000 to 81,999,999 of `TinyStories-train.txt`, sha256
`325732e6…`, 400 windows). Files: `origin_raw.json` (every measure, every model and start, the CKA matrix, the gates),
`origin_result.json` (written by the frozen `origin_report.py`, `ead3a4f2…`). *Measured*, on this architecture,
recipe and text only.

## Gate G1 fired on a defect of the check, not of the gradient

The frozen report marks the run **VOID**: G1 requires every model's gradient check below 0.01, and 7 of 12 read 0.011
to 0.042 (`origin_raw.json`, `gradcheck`). G2, G3 and G4 hold.

The check is wrong, not the gradient. `origin_train.py`'s `gradcheck` compares the engine gradient of 12 single
weights with central differences of the float32 loss at step h = 0.01, and takes the worst relative error, with a
floor of 1e-4 on the denominator. On a weight whose gradient is near that floor, float32 rounding of the loss
dominates the difference quotient. Two tests, on the saved starting weights (`origin_gradcheck_direction.py`):

- **The error falls as the step grows** (`origin_gradcheck_steps_full_s1.txt`, full seed 1, the same 12 weights):
  worst 0.110, 0.033, 0.011, 0.002 at h = 0.001, 0.01, 0.03, 0.1. Truncation error grows with h; rounding error
  shrinks with it. This is rounding.
- **The whole gradient along a random direction** (every parameter at once, so no single small gradient dominates):
  the engine's directional derivative and the central difference at h = 0.01 agree within 1.5e-3 relative on all
  twelve models, median 2.5e-4 (`origin_gradcheck_direction.txt`).

So the gradients the models were trained with are right, and **G1, read as what it was written to test, holds**. The
corrected reading is the result below; the frozen reading (VOID) stands beside it. The check is fixed for later stakes
by using the directional form. The threshold 0.01 was never run against this check before the freeze (the exploring
models ran without `--gradcheck`); that is the defect's origin.

## The lines

| line | stated odds | holds | what was measured |
|---|---|---|---|
| L1 training makes channels | 0.95 | **yes** | w_channel: start 0.001, full 0.738 (gain 0.737, seed spread 0.261) |
| L2 the paper transfers (credited to noise) | 0.30 | **yes** | noise gain 0.522, at least half of the full gain |
| L3 noise or unigram is enough | 0.45 | **yes** | credited to noise |
| L4 wider start, weaker channels | 0.50 | no | full_wide 0.734 against full 0.738 |
| L5 w_resid credited below full | 0.70 | **yes** | credited to init (full gain −0.087 within 2 × spread 0.161) |
| L6 a_top credited to init, noise or unigram | 0.50 | **yes** | credited to init |
| L7 most agreement comes from the data | 0.80 | **yes** | CKA full–full 0.893, full–noise 0.019 |
| L8 words alone reach 0.8 of it | 0.35 | no | full–wordshuf 0.673, below 0.8 × 0.893 = 0.715 |
| L9 GoldWorm within ±0.15 of full | 0.25 | **yes** | GoldWorm 0.645, full mean 0.738 |

Gates: G1 holds as corrected (VOID as frozen); G2 both full models 1.657 and 1.651 bits per byte (bar 3.0); G3 the
planted structure reads 0.985 and the shuffled-weight null's 95th percentile 0.063; G4 the starts' mean w_channel 0.001.

## What it says

- **Channels come from training itself.** Models trained on uniform random bytes, which carry no structure, already
  grow 0.52 of the full models' 0.74. The paper's claim transfers to this architecture. Every rung of data adds some
  (unigram 0.29, byteshuf 0.47, wordshuf 0.63, full 0.74), but the first half needs no data.
- **What the models agree on comes from the data.** Two full models trained from different seeds agree at CKA 0.89;
  a full model and a noise model agree at 0.02. Words in a random order reach 0.67; the order of the words carries the
  rest.
- **So a channel reading says little about the text; agreement between models says much.** A kindscope comparison
  of two models has to subtract what training makes on its own before it credits a structure to what the model learned.
- Wider starts did not weaken channels at 1500 steps (L4). The residual-stream and attention-shape measures are not
  moved by training beyond the seed spread (L5, L6), so they cannot be credited to anything yet.

Limits, as stated: one architecture, one recipe, 1500 steps, two seeds, one text family.
