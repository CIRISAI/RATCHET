# Object work on hold (2026-12-08)

Eric, 2026-12-08: "hold here on any goldworm/object work, freeze/save to main, let's hold for market 4". Where each
piece stands, so it resumes from here:

| piece | state | next step on resume |
|---|---|---|
| PATH-2 (Qwen paths) | frozen (`PREREG_PATH2.md`); staked run stopped at 30 of 120 windows, nothing scored (`PATH2_AMENDMENT_1.md`) | rerun the staked command unchanged |
| GEN-1 (fitted objects) | code at the ABG-1-frozen digest; not preregistered; exploring run (`--n 100 --fitwin 200 --steps 3000`, already-read text) stopped after about 3 h mid-fit, partial log `gen1_exploring_partial.txt` (exploration, not a result) | exploring run again, set odds, write `PREREG_GEN1.md` (score slice 86 to 88 M), staked fit with `--save` |
| ABG-1 (object GoldWorm A/B) | frozen (`PREREG_ABG1.md`, amendment 1) | waits for GEN-1's staked objects |
| ORIGIN-1 | scored (`ORIGIN1_RESULTS.md`) | none |
| trace engine | `experiments/trace_engine` at `d60123e7`, WebAssembly bit-identical to native | none |
| Holon lane GW | their referee bit for bit with `d60123e7`; S32 written independently here from their spec (`../trace_engine/tests/gw_s32_from_spec.py`, sha256 `3068d47c…`, equal to theirs); native S32/T2 logits sha256 `be3b9838…3c41` sent as their pin target; 2026-12-21: their committed `gw.wasm` run from here, 0 bits differ on 16 core and sequence pairs (`../trace_engine/HOLON_KERNEL_CHECK.md`) | FIT32 digest after GEN-1's staked fit |
| kindscope page engine swap | not started; asked of Eric whether to wait for ABG-1 | Eric's answer |
