#!/usr/bin/env bash
# Regenerates the Study records of the clean paper from its markers, checks them, and prints every result's colour.
# Run from anywhere inside a checkout: tools/evidence/paper_statements.sh
# STUDY (default ../CIRISStudy beside the checkout's parent, else ~/CIRISStudy) holds format/study.py; it is only read.
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
cd "$root"
study="${STUDY:-}"
for d in "$study" "$root/../CIRISStudy" "$root/../../CIRISStudy" "$HOME/CIRISStudy"; do
  if [ -n "$d" ] && [ -f "$d/format/study.py" ]; then study="$d"; break; fi
done
node study/forward/paper.clean/make_records.mjs
if [ -n "$study" ] && [ -f "$study/format/study.py" ]; then
  python3 "$study/format/study.py" check study/forward/paper.clean/records | tail -1
else
  echo "no CIRISStudy checkout found (set STUDY); records not checked" >&2
fi
node tools/evidence/graph.mjs --paper papers/one_walk/one_walk.tex --no-write --tree .
