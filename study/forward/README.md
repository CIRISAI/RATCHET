# The forward store

RATCHET's own Study records, written at the time of a run. The format is CIRISStudy's `ciris/study/0`: statement,
comparison, link, use. Empty on 2026-12-22.

- `study/forward/<experiment>/records/<id>.json`: one record a file, named by its id. An id starts with its experiment.
- `study/forward/<experiment>/cited/<id>.json`: copies of the older records this experiment stands on.
- `study/forward/<experiment>/reviews/`: the reviews of its plan and the reads of its mends.
- A use ties a statement to a task as `RATCHET RT6`, or to an issue as `#34`.

Check a folder, with the older records it names counted as held:

    python3 ../CIRISStudy/format/study.py check study/forward/EXPERIMENT/records --also ../CIRISStudy/fields/conduct/ratchet/store/records

`graph.jsonl` here, when present, is written by `tools/evidence/graph.mjs` and never edited by hand. Pass `--no-write` to
leave it alone.

CIRISStudy reads this folder on the default branch (`harness/forward.py`) and takes records in byte for byte. It has no
folder to take RATCHET's into yet: making one is the research lead's call. A record Study has taken in is never edited.
