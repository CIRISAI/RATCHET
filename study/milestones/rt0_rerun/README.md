# S5a's new kernel, run again in a RATCHET session's container

2026-12-22. A recheck of CIRISHolon's S5a kernel by the four commands its session gave, on a machine that is not
CIRISHolon's. Nothing here is a new result: it says the committed bytes, gates, plants and referee give on a second
machine what `engine/kernel/S5_RESULTS.md` says they give. **Measured**, on this one container, once.

## What was run on

- CIRISHolon `worktree-water-cube-relational-kernel` at `6c08664b3ad323ba057c7242e37175f33db65dae`, a detached
  worktree of a shallow clone (60 commits deep on that branch), read only. Nothing was pushed.
- x86-64 Linux 6.18.44, Intel Xeon at 2.30 GHz, 4 cores, 16 GB; glibc 2.39; Node 22.24.0; rustc and cargo 1.97.0
  (CIRISHolon's record names rustc 1.95.0); wasm-tools 1.264.0, built here by `cargo install wasm-tools --version
  1.264.0 --locked`.
- Every command ran from `engine/kernel` unless it says otherwise, at `nice -n 19`.

## What it printed

| Command | Result | Log | Times (UTC) |
|---|---|---|---|
| `sha256sum -c pins5.sha256` | `pins5.json`, `src_s5/9a_table5.wat` and `kernel_s5.wasm` each `OK`. The binary is 163,229 bytes, sha256 `c9e81dca514d05437e85d2defd13f712623ac9c811709dc5762cd8c9337148ae` | none kept | before 01:57 |
| `node gate5.mjs`, first run | **7 of 8.** M9 red: `spawnSync wasm-tools ENOENT`. The tool was not installed yet; the other seven gates passed | `gate5_here_run1.log` | ended 01:57 |
| `node gate5.mjs`, twice, with wasm-tools on the path | **8 of 8** on both. The two runs are equal on every line but M10 (the timing line). Against CIRISHolon's committed `s5_runs/gate5_run9.log` they are equal on every line but M10 and that log's closing `exit=0`, which these logs do not write | `gate5_here_run2.log`, `gate5_here_run3.log` | 01:59:29 to 01:59:57 |
| `node plants5.mjs`, first run | **36 of 36 caught**; "36 of 36 change a gate line or read line of the control"; the control (the unplanted kernel) red on nothing. Equal to CIRISHolon's committed `s5_runs/plants5_run6.log` on every line but the durations and the control's timing line: each plant's name, red gates, allowed list and exit, and every gate line and read line it changes | `plants5_here_run1.log` | 02:00:11 to 02:09:57 |
| `node plants5.mjs`, second run, nothing else running | **36 of 36 caught**, and equal to the first run on every line but the durations and the timing line | `plants5_here_run2.log` | 02:12:22 to 02:22:22 |
| from `engine`: `cargo test --release -p holon-kernel-ref --test kernel5_ref` | **11 passed, 0 failed** (M0, the referee's half) | `m0_here_run1.log` | 02:05:19 to 02:08:22 |
| from `engine`: `cargo run -q --release -p holon-kernel-ref --example pin5`, then `sha256sum -c pins5.sha256` | the referee wrote `pins5.json` again (636,089 bytes) and the table; all three digests `OK`; `git status` clean after it | `m0_here_run1.log` | 02:08:22 to 02:08:42 |
| `bash gate5_m9.sh` | "fork base held; **10 of 10** gate and plant runs exit 0": 15 of 15 fork-base files equal to `65e35171`'s, the sixteen build to `63b2e2fd…baaae`, and S0's to S4's five gates and five plant drivers pass on `kernel_s5.wasm` | `gate5_m9_here_run1.log` | 02:10:30 to 02:11:03 |

The gate's own timing line read 580.4, 584.5 and 580.2 microseconds a step for `m_advance` on the slab: the first
while wasm-tools was being built on the same machine, the other two with nothing else of this session running. All
three are inside the span of the M10 lines CIRISHolon records (0.563 to 0.597 ms). The referee was not timed here, so
this says nothing about parity.

The first plant run and the referee's run overlapped in time, and that was a fault of this recheck: the pin writer
rewrote `pins5.json`, which every gate run reads, while plants 30 to 32 (`gmin5_1`, `ledger_row_every_step`,
`declared_bit_cleared`) were running. It wrote the same bytes, and those plants' lines equal CIRISHolon's log. The
second plant run was made with nothing else running, for that reason.

## What was not run

- The debug build of the referee's test (`gate5.mjs` names "release and debug").
- CIRISHolon's `engine/ci-gates.sh` as a whole.
- Any timing of the referee.

## Digests of the logs

```
470106f25bb8f73e701536f86603e452c589a79f552cf110d3915af329eba195  gate5_here_run1.log
16e8e96fae2f3474bed8527db6e447702d5402a9a8be5dc74c600f865bdffbf9  gate5_here_run2.log
9935aa2d3c058b7968ad710921316e8070b16105b0e40f3fa0ba67bbe87f0b3d  gate5_here_run3.log
44d04f8c92b34450d7f7f4c5702386f9bc1d2c79eaa5c0e843c4de00304e0a0b  gate5_m9_here_run1.log
24f129cc0d1eaaea719ea8aade049ef6979809ef5f8a115c04dcb0df8b0397f4  m0_here_run1.log
c459987aa639e6509c6080ecf4979e2e6100724865ea21c2d80e8ff7e8d1bf80  plants5_here_run1.log
548cea9a613dd38dd9d6477b09e2aaecbe2880d90e3b70fb971f4d0a0c6251db  plants5_here_run2.log
```
