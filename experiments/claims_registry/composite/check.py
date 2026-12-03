#!/usr/bin/env python3
"""Check the composite description and print what it covers.

  python3 check.py [--cc <CIRISConstitution checkout>] [--holon <CIRISHolon checkout>]

1. Every word in vocab.tsv that is not the language's own is found in the text it is said to come from.
2. Every block uses only fields and values vocab.tsv has, and sits in its layer's directory (lang.load_all).
3. Every id a block names is a block: a system's parts, routes, changes and claims; a route's ends; a change's subject
   and the route it cites; a claim's subject and signer; a `gap:`; a market's `waits_on`.
4. Every hole in gaps.comp cites only words vocab.tsv has, and names an issue.
Then the tables: the system layer by layer, and each market against the holes it waits on.
"""
import argparse, os, sys
import lang as L

ap = argparse.ArgumentParser()
ap.add_argument("--cc", default=os.path.expanduser("~/CIRISConstitution"))
ap.add_argument("--holon", default=os.path.expanduser("~/CIRISHolon"))
a = ap.parse_args()
err = []

# 1. the words
n = {}
for v in L.V:
    n[v["source"]] = n.get(v["source"], 0) + 1
    if v["source"] == "language":
        continue
    p = v["where"].replace("HOLON:", a.holon + "/") if v["where"].startswith("HOLON:") else os.path.join(a.cc, v["where"])
    if not os.path.exists(p):
        err.append(f"vocab: {v['word']}: no file {p}")
    elif v["word"].split(":{")[0] not in open(p).read():
        err.append(f"vocab: {v['word']} is not in {v['where']}")
words = {v["word"] for v in L.V}

# 2. the blocks
try:
    B = L.load_all(a.cc)
except L.CompError as e:
    sys.exit(f"REFUSED {e}")
by = {(b["kind"], b["id"]): b for b in B}


def need(b, kind, i, what):
    if (kind, i) not in by:
        err.append(f"{b['_at']}: {what} `{i}` is not a {kind} block")


# 3. the references
for b in B:
    k = b["kind"]
    for g in L.lst(b.get("gap", "")):
        need(b, "gap", g, "gap")
    if k == "system":
        for f, kind in (("parts", "part"), ("routes", "route"), ("changes", "change"), ("claims", "claim")):
            for i in L.lst(b.get(f, "")):
                need(b, kind, i, f)
    if k == "part":
        for i in L.lst(b.get("parts", "")) + [x.split()[0] for x in L.lst(b.get("below", ""))]:
            need(b, "part", i, "part")
        if "owner_binding" in b:
            need(b, "part", b["owner_binding"], "owner")
        if "stages" in b and not os.path.exists(os.path.join(L.HERE, b["stages"])):
            err.append(f"{b['_at']}: no stage file {b['stages']}")
    if k == "route":
        for f in ("from", "to"):
            if f not in b:
                err.append(f"{b['_at']}: a route has `{f}`")
            else:
                need(b, "part", b[f], f)
    if k == "change":
        need(b, "part", b.get("of", ""), "of")
        if "cites" in b:
            need(b, "route", b["cites"], "cites")
    if k == "claim":
        need(b, "part", b.get("by", ""), "by")
        if ("part", b.get("about")) not in by and ("system", b.get("about")) not in by:
            err.append(f"{b['_at']}: about `{b.get('about')}` is not a part or a system")
        if "evidence" in b and not os.path.exists(os.path.join(L.HERE, b["evidence"])):
            err.append(f"{b['_at']}: no evidence file {b['evidence']}")
    if k == "gap":
        for w in L.lst(b.get("has", "")):
            if w not in words:
                err.append(f"{b['_at']}: `{w}` is not in vocab.tsv")
        if not b.get("issue"):
            err.append(f"{b['_at']}: a gap names its issue")
    if k == "market":
        for g in L.lst(b.get("waits_on", "")):
            need(b, "gap", g, "waits_on")
        for r in L.lst(b.get("reads", "")):
            if r not in L.LAYER:
                err.append(f"{b['_at']}: reads `{r}` is not a layer")

# the tables
print("words: " + ", ".join(f"{c} from {s}" for s, c in sorted(n.items())))
for s in (b for b in B if b["kind"] == "system"):
    print(f"\nsystem {s['id']}: {s['plain']}")
    for layer, (f, kind, q) in enumerate((("parts", "part", "what is in it"), ("routes", "route", "what can reach what"),
                                          ("changes", "change", "what may change, and on whose word"),
                                          ("claims", "claim", "what is said about it, and what backs that")), 1):
        print(f"  layer {layer}, {kind}: {q}")
        for i in L.lst(s.get(f, "")):
            b = by.get((kind, i), {})
            arrow = f"  {b.get('from')} -> {b.get('to')}" if kind == "route" else ""
            hole = f"   [hole: {b['gap']}]" if b.get("gap") else ""
            print(f"    {i:15s}{arrow:20s} {b.get('plain', '')}{hole}")
used = {f for b in B if b["kind"] in L.LAYER for f in b}
unused = sorted(f for k in L.LAYER for f in L.FIELDS[k] if f not in used)
print(f"\nfields no system here uses yet: {', '.join(unused)}")
print(f"\n{'market':7s} {'reads':13s} {'reading':8s} {'waits on':18s} title")
for m in (b for b in B if b["kind"] == "market"):
    print(f"{m['id']:7s} {m.get('reads', '') or '-':13s} {m['reading']:8s} {m.get('waits_on', '') or '-':18s} {m['title']}")
print(f"\n{sum(b['kind'] == 'gap' for b in B)} holes, each a row of {by[('gap', 'one-unit')]['issue']}")
if err:
    print("\n".join(["", "ERRORS"] + err))
    sys.exit(1)
print("\n0 errors")
