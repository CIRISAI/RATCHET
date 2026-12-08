# CAL-Q1 results: the referee lane reproduces Qwen3.5-0.8B

Scored 2026-12-08 against `PREREG_CALQ1.md` (sha256 `3066ceab…4f92`, frozen at RATCHET 695dd352). Reference: CI run
48089694359 (transformers 5.27.0, torch 2.15.0+cpu, float32). Engine: `src/lib.rs` at 695dd352, unchanged since the
freeze. Measured on the processor of one x86 machine, 154 s for both runs.

**All five lines hold and both gates hold.** The lane is calibrated on these six texts (215 positions).

| text | positions | top-1 agrees | largest logit difference | largest KL | largest layer-state error | cached decode |
|---|---|---|---|---|---|---|
| story | 36 | 36 | 5.9e-5 | 1.2e-11 | 9.2e-7 | 1.4e-5 |
| json | 36 | 36 | 3.5e-5 | 3.7e-11 | 1.5e-6 | 1.9e-5 |
| code | 47 | 47 | 3.3e-5 | 1.6e-11 | 1.2e-6 | 1.4e-5 |
| multilingual | 20 | 20 | 2.6e-5 | 1.4e-11 | 8.0e-7 | 1.1e-5 |
| law | 40 | 40 | 1.9e-5 | 8.9e-12 | 9.3e-7 | 1.2e-5 |
| chat_tool | 36 | 36 | 3.9e-5 | 6.9e-12 | 1.7e-6 | 2.3e-5 |

| line | bar | worst | holds |
|---|---|---|---|
| C1 top-1 at every position | 215 of 215 | 215 of 215 | yes |
| C2 largest logit difference | ≤ 0.01 | 5.9e-5 | yes |
| C3 largest KL | ≤ 1e-5 | 3.7e-11 | yes |
| C4 layer-state error | ≤ 1e-4 | 1.7e-6 | yes |
| C5 against the cached decode | ≤ 0.01 | 2.3e-5 | yes |

Gates: **G1** the planted fault (no rotary turn on the keys) moved the chat text's logits by up to 4.08 (bar > 0.1),
changed its top-1 at 1 of 36 positions and its layer states by 13%: caught. **G2** the reference's cached decode agrees
with its full pass within 3.5e-5 on every text (bar 0.01).

Odds stated were 0.85, 0.70, 0.80, 0.60, 0.70; all five held, with margins of two to six orders of magnitude. The odds
were set for a first port of a new architecture with no run behind it; this port had no defect.

What this does not show: long contexts (the longest text is 47 tokens), Qwen's published benchmark scores, the
multi-token-prediction head, or any speed. The lane is a correct reference, not a fast one.
