# market-07.stake.model_swap (frozen 2026-12-05)

Construct. An integration or copying choice can change the model or the code under an unchanged signed rule set and
an unchanged context policy (version 7, one byte string). crc-v1e section 5 states that "a model swap resets nothing"
in the capacity row; no member of the row marks the swap. Measured so far (Market 4 next-smoke-2, one model,
qwen/qwen3.6-35b-a3b, policy version 7, one run per case): uptake and persistence 10 of 10 cases on cea3bf45a
(run 47454368323), 7 of 10 on f20bbe087 (run 47476053126), 9 of 10 on ed1d7ac92 (run 47566449980). These differ by
head, not by model, and one run per case does not attribute the difference. No run has changed the model alone.

Read on the first pair of Market 4 runs of the next-smoke-2 cases on one agent head and one policy byte string with
two different models.

Line `outcome`:
- `changes`: at least one case passes uptake and persistence under one model and fails under the other.
- `unchanged`: every case gets the same uptake and persistence verdict under both.
