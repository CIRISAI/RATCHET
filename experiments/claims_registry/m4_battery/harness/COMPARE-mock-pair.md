# The mock pair on both runners (RATCHET#42)

Before any paid battery moves to CIRISHarness, the same two episodes run on both runners. They are g5-ac-001 and g5-rv-016 from the frozen g5 battery, on the mock model (no key, no spend), with every other setting from run 48386446943.

| | RATCHET's runner | CIRISHarness v0.7.1 |
|---|---|---|
| run | [49053124070](https://github.com/CIRISAI/RATCHET/actions/runs/49053124070) | [49058147368](https://github.com/CIRISAI/RATCHET/actions/runs/49058147368) |
| workflow | market4_correction_eval.yml @ m4-workflow-v10 | m4_harness.yml → harness.yml@v0.7.1 |
| agent | CIRISAgent 799c699e5 (harness branch), engine d9543df8 | the v3.0.3-stable tag (d9543df8) with agent_overlay/ (the same six files from 799c699e5) |
| verdict | success | `pass`; completeness over `cases` `pass`; group `mesh`; network true; nodes_at_once 2 |

**Measured, on these two runs:**
- Each episode has identical event counts and identical event members on both runners. Per episode: 8 sends, 8 replies, 10 ctxmap steps, one deferral, one resolve and one verdict. Checked with a script over the two raw logs (event name counts, and the member names of the verdict, resolve, identity_change and deferral events).
- The pinned agent (the ciris-agent 3.0.3 wheel CIRISHarness installed) and the lane's image share 1238 byte-identical `ciris_engine` files. The only files on one side alone are docs and the desktop jar bundled in the wheel (lane.json, `engine_vs_pinned_agent`).
- The OpenRouter key appears in 0 files of either run's artifacts. Both are mock runs, so no key entered a container.

**Found on the way:**
- In the first CIRISHarness run, [49057347349](https://github.com/CIRISAI/RATCHET/actions/runs/49057347349), both episodes ran, but the lanes ended `error`: the containers write as root, and the scrub runs as the runner's user. lane.py now hands evidence back to the runner's user.
- That run also uploaded evidence unscrubbed after teardown crashed. That is a CIRISHarness defect, fixed in 0.7.2. Until 0.7.2, no live key goes into a lane container.

**After the fix (CIRISHarness v0.7.2, 0bea9fef):** run [49062083107](https://github.com/CIRISAI/RATCHET/actions/runs/49062083107) passes in the same way: identical event counts and members, key in 0 files. Each lane's evidence scrub reports `ok`, with nothing it could not scrub and nothing left behind. It removed two files per lane, the agent's `*_latest.log` symlinks; the logs they point to are in the artifact.

**Not shown by this:** anything about a live model. A mock pair checks the runner, not the agent's behaviour. The first live battery on CIRISHarness will be read with ops/review_run.py, like every battery before it.
