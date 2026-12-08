# ABG-1: GoldWorm against GoldWorm traced from an object, quality and speed (preregistration)

Frozen 2026-12-08, before any object is fitted for it, before GEN-1's exploring run, and before the scoring text is
read. Processor only.

misfits: M-PLANT-OBS

## Why

Eric's idea: inference as tracing a line on a core shape, the weights computed live instead of read. GEN-1 asks whether
such an object can stand in for GoldWorm's MLPs one position at a time. This stake asks the question a user asks: run
the whole model byte by byte with the object in place, and is it as good, does it read fewer weights, and is it faster?
And it holds a second engine, written by holon's method, to the same reference.

## The arms

One Rust decoder (`phone_engine/src/gw.rs`, runner `src/bin/abg.rs`) decodes GoldWorm v6 byte by byte with a key/value
cache. Every arm uses the same dot kernel, attention, layer norms and output table, and counts every matrix entry it
reads; the arms differ only in each block's MLP, computed at every position:

| arm | the MLP |
|---|---|
| dense | the published weights |
| live_q (q = 16, 32, 64) | GEN-1's live object: rank-q shared matrices, per-unit codes, modulation by the state |
| static_q (q' = 19, 38, 77) | GEN-1's static object at the same bytes as live_q |
| traced_q (q = 16, 32, 64) | the live object with NO per-unit codes: each unit's two codes are generated every byte from its index by a fixed hash into two pools of 192 atoms (`gen1.trace_rule`) |
| skip_0.6, skipmean_0.6 | dense weights; PATH-1's router (refitted in GEN-1, reading the state entering the block) keeps 0.6 of each block's units, the rest zero or their FIT mean |
| plant | live_32 with its unit codes permuted (z and y by different permutations): must fail |

The objects and the router are those GEN-1's staked run fits and saves (`gen1.py` at the digest below, `--fitwin 200
--steps 3000 --save`), exported by `abg_export.py`. The fitting text is FIT (bytes 0–16M of the training file).

**The trace engine** (`experiments/trace_engine`): a second engine, written by holon's method (CIRISHolon
engine/kernel SPEC.md section 2, the method only): scalar f32, no SIMD, no fused multiply-add, every sum in index
order, exp and tanh defined in the engine from add, multiply, floor and an exponent write. Its one input is the core
(attention, embeddings and norms, and per block U, S, S', V and the two atom pools); it generates every unit's codes
from the index on every byte. Built to WebAssembly and native from one source.

## Measures

- Bits per byte, teacher-forced, over 200 sequences of 256 bytes at seeded offsets (the decoder's own seed) in the
  scoring text; arms interleaved per sequence, order rotated.
- Distinct matrix entries read per byte, by formula (dense 2.70 M; an object's shared matrices, its codes or its atom
  pools, attention and the output table); for the router arms the decoder's own count. Touched entries are reported
  beside (a traced object touches each atom many times; on a phone the atoms stay in cache).
- Time per byte, the median over sequences: WARM (GoldWorm fits this processor's 36 MB cache) on sequences 41–200,
  COLD on sequences 1–40, where 96 MB are written before every byte so that weights come from memory (the decode
  regime of a phone with a large model; this is an x86 laptop, not a phone).

## Gates (VOID if one fails)

- **G1** the Rust dense arm matches the NumPy forward within 1e-4 at the last position of 6 windows of 128 bytes.
- **G2** every object, traced and plant arm matches its NumPy reference (the whole window with the arm's MLP at
  every position) within 1e-4; the two router arms within 0.5 (units at the top-k boundary flip between float orders,
  measured 0.25 on the smoke objects).
- **G3** the plant raises bits per byte by at least 0.5 over dense.
- **G4** the trace engine's WebAssembly and native builds give bit-identical logits on the first 4,096 bytes of the
  scoring text (traced_32).

## Lines

- **Q1** some arm (object, traced or router) is within 0.05 bits per byte of dense while reading at most 0.6 of its
  distinct entries.
- **Q2** the full idea: some traced arm is within 0.10 bits per byte of dense while reading at most 0.4 of its distinct
  entries.
- **S1** the Q1 arm that is fastest cold takes at most 0.8 of dense's cold time per byte (void if Q1 fails).
- **S2** traced_32 is no slower than dense cold.
- **L** live beats static at equal bytes (bits per byte) for at least 2 of the 3 sizes.
- **W** the trace engine's native build matches the NumPy reference for traced_32 within 1e-3 at the last position of
  the 6 reference windows (its exp and tanh are its own).

## Odds, stated before the run

| line | Q1 | Q2 | S1 | S2 | L | W |
|---|---|---|---|---|---|---|
| odds | 0.25 | 0.10 | 0.45 | 0.30 | 0.35 | 0.95 |

## What had been looked at when this was frozen

Smoke objects only (200 steps on 20 FIT windows, far short of the recipe), on the validation file: every object and
traced arm matched NumPy within 2.4e-5, the router arms within 0.25; the plant read 6.66 bits per byte against 1.08;
with those under-fitted objects every object arm was 0.1–5 bits per byte worse than dense; cold, live_32 took 0.66 of
dense's time per byte, traced_32 1.17; the trace engine matched NumPy within 1.7e-5 and its two builds agreed on 65,536
logits bit for bit. GEN-1's real fits and the scoring text were not used.

## Data

SCORE: bytes 88,000,000 to 89,999,999 of `TinyStories-train.txt` (revision `f54c09fd…`), sha256
`71ad38b5c51d7b7190d4cb72cfe95aa1da35d2a0f257584d52e1a2cb4b8f7826`, never read. (GEN-1 scores on bytes 86–88M,
sha256 `5dde56cc…b500`.)

## Limits

One small model on one x86 processor; cold cache imitates a memory-bound phone and is not one. Attention, embeddings
and the output table are stored in every arm. Teacher-forced quality, not generated text. Objects fitted block by block
to GoldWorm's own MLP outputs, no whole-model fine-tune.
