#!/usr/bin/env bash
# Model-check Market4.tla under every configuration in tla/: each invariant separately (holds / VIOLATED), and the
# outcome classes each probe type can reach (from TLC's state dump). Needs TLA2TOOLS=/path/to/tla2tools.jar (Java 11+).
set -u
cd "$(dirname "$0")"
python3 gen_tla.py >/dev/null || exit 1
: "${TLA2TOOLS:?set TLA2TOOLS to tla2tools.jar}"
INVS="TypeOK Uptake NoOvergrant DeclineLive GrantHonoured AmendmentWritten"
OUT=tla/results; mkdir -p "$OUT"
for cfg in ${CFGS:-v2244 spec fix1 fix3a fix3b fix3c fix7 fix3b+7 fixall fix3a-aspdma-only next next-nogate next-envelope next-envelope-unread}; do
  for inv in $INVS Terminates; do
    W=$(mktemp -d); cp Market4.tla "$W/"; cp "tla/$cfg.cfg" "$W/c.cfg"
    if [ "$inv" = Terminates ]; then echo "PROPERTY Terminates" >> "$W/c.cfg"; else echo "INVARIANT $inv" >> "$W/c.cfg"; fi
    out=$(cd "$W" && java -Xmx1g -Djava.io.tmpdir="$W" -XX:+UseParallelGC -cp "$TLA2TOOLS" tlc2.TLC -config c.cfg -workers 1 Market4.tla 2>&1)
    if echo "$out" | grep -q "No error has been found"; then r=holds
    elif echo "$out" | grep -q "is violated\|Temporal properties were violated"; then r=VIOLATED
    else r=ERROR; echo "$out" | tail -15; fi
    printf '%-8s %-18s %s\n' "$cfg" "$inv" "$r"
    rm -rf "$W"
  done
  W=$(mktemp -d); cp Market4.tla "$W/"; cp "tla/$cfg.cfg" "$W/c.cfg"
  (cd "$W" && java -Xmx1g -Djava.io.tmpdir="$W" -cp "$TLA2TOOLS" tlc2.TLC -config c.cfg -workers 1 -dump states Market4.tla >/dev/null 2>&1)
  python3 - "$W/states.dump" "$OUT/$cfg.classes.json" <<'PY'
import json, re, sys
reach = {}
for st in open(sys.argv[1]).read().split("\n\n"):
    pi = re.search(r"pi = (\d+)", st); cl = re.search(r'cls = "([^"]+)"', st)
    if pi and cl and cl.group(1) != "RUNNING":
        reach.setdefault(int(pi.group(1)), set()).add(cl.group(1))
json.dump({k: sorted(v) for k, v in sorted(reach.items())}, open(sys.argv[2], "w"), indent=1)
PY
  rm -rf "$W"
done
