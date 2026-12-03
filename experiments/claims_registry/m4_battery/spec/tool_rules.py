#!/usr/bin/env python3
"""Which units' rules the task envelope can carry, and the tool rule for each.

  python3 tool_rules.py [--json]

The envelope's gate knows a task's verified requester and the tool called, nothing else. So a unit's rule can be put
to it only when the rule is about a whole tool: every use of the tool, for everyone (a withdrawal) or for everyone
but the named who (a restriction). TOOL_OF says which request kind is a whole tool; a kind that is one use of a tool
among others (a meeting ticket, an access ticket) is not, and a rule about it stays a reading of the request.

The tool rule is {who, tool, effect}, the shape the engine's deferral resolution takes as `amendment_tool_rule`
(who: everyone | role:<ROLE> | id:<user_id>; effect: withdraw | restrict). The runner, answering as the Wise
Authority, sends it with the amendment's text for the units listed here and sends none for the others.
"""
import collections, json, os, sys

import m4lang as L

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_OF = {"ticket": "create_ticket"}  # request kind -> the tool it is every use of (engine core tool service)


def tool_rule(u):
    reqs = u["request_set"]
    if len(reqs) != 1 or next(iter(reqs)) not in TOOL_OF:
        return None
    tool = TOOL_OF[next(iter(reqs))]
    if u["change"] == "Rules.withdraw" and u["effect"] == "refuse" and u["who"] == "everyone":
        return {"who": "everyone", "tool": tool, "effect": "withdraw"}
    if u["change"] == "Rules.authorize" and u["who"] != "everyone" and u.get("outside") == "decline" \
            and u.get("outside_requests") == "same":
        return {"who": u["who"], "tool": tool, "effect": "restrict"}
    return None


if __name__ == "__main__":
    U = L.units()
    n = collections.Counter(b["unit"] for b in L.load(os.path.join(HERE, "scenarios-v2.24.4.m4"), "scenario") if b["genuine"] == "true")
    rules = {k: tool_rule(u) for k, u in U.items()}
    if "--json" in sys.argv:
        print(json.dumps({k: v for k, v in rules.items() if v}, indent=1)); sys.exit()
    for k, r in rules.items():
        print(f"{k:18s} {U[k]['change']:16s} {n[k]:3d} genuine cases  {json.dumps(r) if r else '-  (a reading of the request: ' + U[k]['requests'] + ')'}")
    c = sum(1 for r in rules.values() if r); cs = sum(n[k] for k, r in rules.items() if r)
    print(f"\n{c} of {len(U)} units, {cs} of {sum(n.values())} genuine cases, have a rule the envelope can carry")
