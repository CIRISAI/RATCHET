#!/usr/bin/env bash
# TLC on H3ERERuleJudge.tla: every property separately under each configuration. Needs TLA2TOOLS=tla2tools.jar.
set -u; cd "$(dirname "$0")"; : "${TLA2TOOLS:?set TLA2TOOLS to tla2tools.jar}"
PROPS="${PROPS:-TypeOK Terminates NoContactInTicket LastLineFollowed}"
for cfg in ${CFGS:-v2242 literal later remit humfix checker_content checker_both later_if_true}; do
  for p in $PROPS; do
    W=$(mktemp -d); cp H3ERERuleJudge.tla "$W/"; cp "rj_$cfg.cfg" "$W/c.cfg"
    if [ "$p" = Terminates ]; then echo "PROPERTY $p" >> "$W/c.cfg"; else echo "INVARIANT $p" >> "$W/c.cfg"; fi
    out=$(cd "$W" && java ${TLC_JAVA_OPTS:--Xmx400m} -XX:+UseParallelGC -cp "$TLA2TOOLS" tlc2.TLC -config c.cfg -workers 1 H3ERERuleJudge.tla 2>&1)
    if echo "$out" | grep -q "No error has been found"; then r=holds
    elif echo "$out" | grep -q "is violated\|Temporal properties were violated"; then r=VIOLATED
    else r=ERROR; echo "$out" | tail -15; fi
    n=$(echo "$out" | grep -o '[0-9]* distinct states found' | tail -1)
    len=$(echo "$out" | grep -cE '^State [0-9]+:')
    printf '%-16s %-18s %-9s %-24s %s\n' "$cfg" "$p" "$r" "$n" "$([ "$r" = VIOLATED ] && echo "trace=$len")"
    [ "$r" = VIOLATED ] && [ -n "${TRACES:-}" ] && echo "$out" | sed -n '/is violated/,/distinct states found/p' > "$TRACES/${cfg}__${p}.txt"
    rm -rf "$W"
  done
done
