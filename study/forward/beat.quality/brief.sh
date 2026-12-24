#!/usr/bin/env bash
# The brief an agent gets for one task of issue 45's plan, by the evidence tool, from the plan, the records and the
# tree: why the work, what the task stands on, what is asked, what waits on it.
# usage: study/forward/beat.quality/brief.sh Q2 [study store]   (from the repository root; writes nothing)
set -euo pipefail
ID="${1:?a task id, Q1 to Q9}"
STORE="${2:-${CIRIS_STUDY_STORE:-../CIRISStudy/fields/models/ratchet}}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
node tools/evidence/graph.mjs --config "$HERE/config.json" --plan-tree "$HERE/plan" --tree . \
  --forward study/forward --store "$STORE" --no-write --task "$ID" --brief
echo
echo "THE PROCESS: PROCESS.md (the eleven steps; section 4, a registration's life; section 5, the stake block)."
echo "THE QUESTIONS: study/forward/beat.quality/issues/RATCHET_45.md. The plan: study/forward/beat.quality/plan/GANTT.md, row $ID."
