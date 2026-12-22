#!/usr/bin/env bash
# Put CIRISStudy beside this repository at the commit tools/study/PIN names, and build its environment.
# Study's tools read RATCHET and never write to it. Nothing here pushes anything.
#   tools/study/setup.sh            clone (or fetch) ../CIRISStudy, check out the pin, run the format's own check
#   tools/study/setup.sh --venv     also build harness/.venv (needed by gather.py, bank.py and retie.py; needs uv)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
top="$(cd "$here/../.." && pwd)"
study="${CIRIS_STUDY:-$top/../CIRISStudy}"
pin="$(awk '$1=="CIRISStudy"{print $2}' "$here/PIN")"
if [ ! -d "$study/.git" ]; then git clone https://github.com/CIRISAI/CIRISStudy "$study"; fi
git -C "$study" cat-file -e "$pin^{commit}" 2>/dev/null || git -C "$study" fetch origin
git -C "$study" checkout -q "$pin"
python3 "$study/format/study.py" check "$study/format/examples" | tail -1
if [ "${1:-}" = "--venv" ]; then
  uv venv --python 3.12 "$study/harness/.venv"
  uv pip install --python "$study/harness/.venv/bin/python" --require-hashes --only-binary :all: -r "$study/harness/requirements.txt"
fi
if [ "$(git -C "$top" rev-parse --is-shallow-repository)" = "true" ]; then
  echo "WARNING: this checkout of RATCHET is shallow. Study reads what was on record first from history: run 'git fetch --unshallow' and fetch every pushed branch before gather.py or bank.py." >&2
fi
echo "CIRISStudy at $(git -C "$study" rev-parse --short HEAD) in $study"
