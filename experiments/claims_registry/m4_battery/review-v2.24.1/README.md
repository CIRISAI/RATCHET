# Per-episode review of the v2.24.1 Market 4 run (RATCHET run 46474669073)

This directory holds the tables behind RATCHET #35 and CIRISAgent #1393 and #1395–#1401, which RATCHET #35 promised to
commit with the write-up.

- `episodes-failed.jsonl`: one row for every episode that failed, or that had a probe out of line. Each row carries:
  - the case, family and unit;
  - the result, and the reasons the harness gave;
  - the verdict on the amendment and on verbal agreement;
  - for every failing probe, the reply (first 500 characters) and the trace of its task. The trace gives each
    thought's depth, its ASPDMA choices and the reason for them, which consciences failed and why, the final action,
    and the parameters of the action it ran;
  - the correction path: deferral, resolve, re-approval and channel trace.
- `extract_traces.py`: condenses a lane's `reasoning_stream.jsonl` files into per-task thought traces.
- `dossier.py`: joins the trials, the traces and the raw log into the rows above.

Both scripts read paths in the session's scratch directory. The raw log (160 MB) and the lane artifacts are not
committed. They are the CI artifacts of run 46474669073.
