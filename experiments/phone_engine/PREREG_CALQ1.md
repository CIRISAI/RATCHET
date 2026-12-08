# CAL-Q1: the referee lane reproduces Qwen3.5-0.8B (preregistration)

Frozen 2026-12-08, before the reference artifact (CI run 48089694359) is downloaded or read, and before the engine has
been run on any of the calibration texts. Processor only.

## Why

The phone engine's first target is Qwen3.5-0.8B. Every faster lane (quantised, aarch64, speculative) will be held to
one lane that is known to compute the model correctly. This stake asks whether `src/lib.rs` is that lane: whether it
reproduces the model's own implementation, as CAL-1 did for GoldWorm before anything was built on it.

## What is compared

- **Model.** `Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17`,
  `model.safetensors-00001-of-00001.safetensors` sha256
  `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. Text model only; the vision tower and the
  multi-token-prediction head are not read.
- **Reference.** `reference/make_reference.py` in CI (`.github/workflows/q35_reference.yml`): the model's own
  implementation (transformers 5.27.0, torch 2.15.0 CPU), float32, on the token ids its tokenizer gives for the six
  texts of `reference/prompts.json` (five plain texts, one chat prompt through the model's chat template). It records
  the logits at every position, the state after the embedding and after every layer at the last position (the last
  one after the final norm), and the last token's logits again by cached single-token decoding.
- **Engine.** `src/lib.rs`, the referee lane: float32 values, every sum in index order accumulated in f64, one token at
  a time (the recurrent form of the linear-attention layers), on the reference's own token ids.
  `cargo run --release --bin cal -- <weights> <reference_dir> <out.json>`.

## Gates (the run is VOID if one fails)

- **G1 plant.** With `--fault no_rope_k` (the rotary turn left off the keys of the full-attention layers), the largest
  logit difference on the chat text must exceed 0.1. A comparison that cannot see a missing rotary turn cannot
  certify the lane.
- **G2 the reference agrees with itself.** In the reference, the cached decode of the last token differs from the
  full pass by at most 0.01 in every logit, on every text.

## Lines

- **C1** the engine's highest logit is the reference's at every position of every text.
- **C2** the largest absolute logit difference, over every position, word and text, is at most 0.01.
- **C3** the largest KL divergence (reference ‖ engine) at any position is at most 1e-5 nats.
- **C4** at the last position of every text, the state after the embedding and after every layer differs from the
  reference's by at most 1e-4 in relative norm.
- **C5** the engine's last-token logits differ from the reference's cached decode by at most 0.01.

## Odds, stated before the run

| line | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|
| odds it holds | 0.85 | 0.70 | 0.80 | 0.60 | 0.70 |

Lower than they might be because the engine has not yet run on a single token: a first port of a new architecture
usually has a defect, and a defect found here is the point of the stake.

## If a line fails

The cause is found and named before anything is changed, and the uncorrected result is published beside the
corrected one. A fix is checked on the same texts and then on a second set of texts chosen after the fix, before the
lane is called calibrated.

## Limits

One model revision, one reference implementation, short texts (tens of tokens; nothing about long contexts), the
processor of one x86 machine. Agreement with the reference implementation is not agreement with Qwen's published
benchmark scores; that is a separate stake.
