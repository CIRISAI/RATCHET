# Holon's GoldWorm kernel and WebGPU arithmetic, run from RATCHET (2026-12-21)

All of it is **measured**, on one cloud container (x86-64 Linux, 4 cores, no GPU; Node v22.23.5, rustc 1.97.0),
against CIRISHolon `main` at `c1ad1427`. Nothing here is a stake and nothing was fitted.

## GoldWorm (lane GW): Holon's kernel against this engine

`tests/gw_vs_native.mjs` runs Holon's standalone `engine/kernel/gw.wasm` (sha256 `319939cf…a9c6`, as committed, not
rebuilt) through its `gw_core_base`, `gw_core`, `gw_reset`, `gw_step` exports on the same core and bytes as this
engine's native binary, and compares every logit's bits. The engine was built from `git archive d60123e7`; the four
cores were written by `tests/gw_s32_from_spec.py`; `T1` to `T4` are SPEC_GOLDWORM section 9's.

| read | result |
|---|---|
| four cores (`S32`, `S16`, `S64`, `S32P`) against the sha256 in Holon's `pinsgw.json` | 4 of 4 equal |
| native logits files against `pinsgw.json`'s `gw-logits` | 16 of 16 equal by sha256 |
| `gw.wasm` against native, 4 cores × `T1`..`T4` (3,817,472 logits) | 0 bits differ |
| this engine's WebAssembly build against native (`wasm_vs_native.mjs`, unchanged), 4 cores × `T1`..`T3` | 0 bits differ on 12 runs |
| `S32`/`T2` logits sha256 | `be3b9838…3c41`, the digest sent on 2026-12-08 |
| control: one bit flipped in one `S32` entry, `gw.wasm` only | 51,154 of 65,536 logits differ |
| speed, `S32`, one thread (decides nothing) | `gw.wasm` 3.3 ms a byte; this engine's WebAssembly 2.3 ms a byte |

Not run here: Holon's other pins (`gw-state`, `gw-codes`, `gw-hash`, `gw-read`, `gw-leaf`, `gw-dot`, `gw-refuse`),
which need their referee's `gwdraws.bin`; the joined `kernel.wasm`; the CUDA producer H-G.

## WebGPU: what is on Holon's main, and what ran here

**GoldWorm is not on WebGPU in any pushed branch** (681 branch heads read on 2026-12-21). `main` carries GoldWorm as
WebAssembly (above) and the WebGPU kernel for S1X step 1's leaves and S0 (`engine/kernel/WGSL_RESULTS.md`), which
emulates binary64 in u32 arithmetic. Lane GW is f32 and is not among that file's owed tasks.

This container's only WebGPU device is SwiftShader (Vulkan on the processor, from the Playwright Chromium), under
Dawn npm 0.6.2: a third shader compiler beside Holon's Metal runs in Node and Chrome.

| read | result |
|---|---|
| Holon's `gate_arith.mjs --plants`, full scale, wasm-tools 1.263.0, their `fma_ref` built here | 125,641,694 cases over 73 operations, 0 differ; every plant's count equal to Holon's M4 record, 14 of 14 convicted (the run was cut by a time limit after the last operation's bits; `f32.demote_f64` and its plant were rerun alone: GREEN) |
| `gate_mem.mjs` (the memory map) | not obtained: the process was killed for memory (15 GiB) while the device compiled the shader |
| `runs/unit/step1.wgsl` (the certified 41,513-byte step-1 shader), pipeline creation only | not obtained: no pipeline after 240 s, memory at 7.4 GiB and rising about 1.8 GiB a minute |
| G-W-UNIT, G-W-DET, G-D-MARKS | not run (they need those pipelines; the Chrome here would use the same device) |

So on this device Holon's f64 library gives WebAssembly's bits on every operation, and the kernel's own shaders
(the leaves, S0) have not been run from RATCHET. They need a machine with a GPU.
