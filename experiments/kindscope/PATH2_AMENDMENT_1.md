# PATH-2 amendment 1 (2026-12-08, before any result)

The staked run was stopped by its author after 30 of 120 windows (about 1 h 45 min in), to release memory to a
critical job on the shared machine that had waited 52 minutes behind it. No output file was written and nothing was
scored. Seen while checking progress: the progress line of windows 29 and 30, which prints the oracle path's KL at
fractions 0.05 and 0.2 for that window (0.763 and 0.138; 0.447 and 0.092). No line's value can be computed from those.

The run is repeated from the start with the frozen code, data and seeds unchanged (`PREREG_PATH2.sha256`), once the
machine is free; it is deterministic up to BLAS summation order. Nothing else changes.
