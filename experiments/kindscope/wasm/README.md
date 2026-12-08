# kindscope-engine: GoldWorm v6 in WebAssembly, with every write exposed

The engine behind the Kindscope page (`docs/kindscope/`). One Rust file, no dependency, built for
`wasm32-unknown-unknown` (78 KB). It runs on the processor only.

- **Forward pass** written from the tensor layout, as `../cal1.py`'s port is. The 13 writes to the state (the
  embedding, then an attention write and an MLP write per block) and the state after each are kept.
- **Interventions** at a write, at one position or all: zero, add a vector, replace, scale, zero one attention head,
  project a direction out of the state, and the **read** about an axis, `v -> e v + (1 - e)(d.v) d`
  (CIRISHolon `lean/CIRISHolon/Read.lean`). The read also takes a span of up to 32 directions, and the read and the
  removal can be taken about a centre (`c + e (v - c) + (1 - e) P_S (v - c)` and `v - P_S (v - c)`).
- **Replay of the last position** from any step under an intervention there, without running the whole sentence
  again. It gives the same answer as a full pass (the model is causal) at a hundredth of the cost.
- **Native build** for long runs: `cargo build --release` gives a shared library that `native.py` calls from Python.
  `tests/gate_read.py` checks the read's algebra and the replay on that build (8 gates).
- **Reverse pass** for a sum of log-probabilities: the gradient with respect to the state after every write and with
  respect to every weight, through the interventions.

## Checks (measured; this machine's processor, no GPU)

| check | result | file |
|---|---|---|
| The published score, on the published 129,429 positions, under CAL-1's windowing | 1.007349096130 bits per byte against the model card's 1.007349040026; difference 5.6e-8 | `cal_result.json` (`examples/cal.rs`) |
| Against an independent NumPy float64 forward pass, ten cases, with and without interventions | logits within 1.6e-5, writes within 3.5e-6 | `parity_result.txt` (`tests/ref.py`, `tests/parity.mjs`) |
| Gradients against central finite differences in float64 (13 writes at 3 positions; up to 13 weight tensors) | within 0.4% on every case | same |
| The page: model starts and its hash is checked, every preset answers, the trace finishes, the cell actions and the weight change run, 20 stakes listed, the fold section reads its three pictures, closed block set | ok | `tests/check_page.py` |

The corpus for the first row is `roneneldan/TinyStories` `TinyStories-valid.txt` (sha256 `94e43181…cb38b4`, the
digest CAL-1 records); it is not kept in the repository.

## Build and check

```
python3 build_site.py                                  # builds the WASM, copies it, the model and hsl.json to docs/kindscope/workbench/
python3 tests/ref.py ../vendor/goldworm-v6/model.safetensors /tmp/ref.json
node tests/parity.mjs ../../../docs/kindscope/workbench/engine.wasm ../vendor/goldworm-v6/model.safetensors /tmp/ref.json
cargo run --release --example cal -- ../vendor/goldworm-v6/model.safetensors <TinyStories-valid.txt> 12
python3 tests/check_page.py
```

## Not claimed

- What the page shows on a reader's own sentence is exploration. No number computed there is a result of the series.
- The read operation has been checked for arithmetic only. Predictions about what it does on this model were recorded
  before it was run on anything meaningful (`../READ1_PREDICTIONS.md`); none is staked or scored.
- Speed was read once in node on this machine: 135 ms for a 256-byte forward pass, 229 ms for the reverse pass.
