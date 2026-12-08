# PATH-1 results

Scored 2026-12-08 against `PREREG_PATH1.md` (frozen at RATCHET ffe486c5), on 400 windows of the unread slice
(bytes 82,000,000–83,999,999 of TinyStories-train, sha256 `9d118290…cff10`). GoldWorm v6, processor only. Not void:
both gates hold (forward against the engine 1.4e-5; keeping every unit 6e-14).

| line | bar | measured | odds | holds |
|---|---|---|---|---|
| W1 narrow | oracle width median ≤ 0.25 | 0.2 | 0.70 | yes |
| W2 narrower than chance | random ≥ 3 × oracle | 1.0 vs 0.2 | 0.90 | yes |
| W3 varies by token | q75 ≥ 4 × q25 | 0.3 vs 0.02 | 0.70 | yes |
| W4 heads | median ≤ 12 of 24 | 13 | 0.40 | no |
| P1 predictable | predicted median ≤ 1.5 × oracle | 0.3 vs bar 0.3 | 0.50 | yes, exactly at the bar (the grid steps 0.25 → 0.3) |
| P2 finds the oracle's units | recall at 0.2 ≥ 0.6 | 0.578 | 0.40 | no |
| A1 pays on this model | bytes read ≤ 0.6 of full | 0.81 | 0.15 | no |

Four of seven held. Unscored, reported beside: at a looser 0.05-nat bar the oracle median is 0.02 and the predicted
median 0.15 (80th percentile 0.3).

What it says: one token's path through the MLPs is narrow (a fifth of the units at the median, a fiftieth for a
quarter of tokens) and much narrower than chance; a cheap predictor reading only the state entering each block finds
a path about 1.5 times as wide, and misses a little over two in five of the oracle's units. It does not pay on
GoldWorm, for a reason the stake named: attention is a third of this model's weights and was read in full, the
predicted path needs its 80th-percentile width (0.6) to hold at 0.01 nats, and heads are not narrow (13 of 24).
Measured on one 2.7M-parameter model; nothing here is measured on Qwen3.5-0.8B.
