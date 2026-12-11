#!/usr/bin/env python3
"""Is the language closed, and is it the language that was locked?

  python3 lock.py            # check; exit 1 on any failure
  python3 lock.py --update   # after a deliberate change to the language: rewrite LANGUAGE.lock

Covers both languages: the Holon Rule Language, HRL (m4lang.py, the .m4 files here; its spec string SPEC is locked) and the composite language
(../../composite/lang.py, its .comp files).

1. Every file loads.
2. Every block survives emit -> parse unchanged (Market 4 language; the generators depend on it).
3. Refusals. From one real block of each kind, a set of wrong blocks is made, one change each: a field the language
   does not have; each required field removed; each closed field given a value outside its set; a field given twice;
   an unknown kind. Every one must be refused. The count is printed; one that loads is a failure.
4. The lock. LANGUAGE.lock holds a sha256 over every table the two languages are made of (kinds, fields, required
   fields, closed value sets, the vocabularies taken from the specifications, vocab.tsv). If a table changes, the
   digest changes and this fails until --update is run, so the language cannot drift by accident.
"""
import glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMP = os.path.join(HERE, "../../composite")
sys.path.insert(0, HERE); sys.path.insert(0, COMP)
import m4lang as M  # noqa: E402
import lang as C  # noqa: E402

fail = []

# 1, 2
blocks = {}
for f in sorted(glob.glob(os.path.join(HERE, "*.m4"))):
    try:
        bl = M.load(f)
    except M.M4LangError as e:
        fail.append(f"load {os.path.basename(f)}: {e}"); continue
    for b in bl:
        blocks.setdefault(b["kind"], b)
        if M.parse(M.emit(b)) != [b]:
            fail.append(f"round trip: {b['kind']} {b['id']}")
try:
    cblocks = C.load_all(os.path.expanduser("~/CIRISConstitution") if os.path.isdir(os.path.expanduser("~/CIRISConstitution")) else None)
except C.CompError as e:
    fail.append(f"load composite: {e}"); cblocks = []
print(f"1-2. loaded: {sum(len(M.load(f)) for f in glob.glob(os.path.join(HERE, '*.m4')))} Market 4 blocks, "
      f"{len(cblocks)} composite blocks; round trip holds")

units = set(M.units())
for b in M.load(os.path.join(HERE, "scenarios-v2.24.4.m4"), "scenario"):
    if b["unit"] not in units:
        fail.append(f"scenario {b['id']}: unit {b['unit']} is not in units.m4")

# 3
made = refused = 0


def must_refuse(what, fn):
    global made, refused
    made += 1
    try:
        fn()
    except (M.M4LangError, C.CompError):
        refused += 1
        return
    fail.append(f"NOT REFUSED: {what}")


for kind, b in sorted(blocks.items()):
    must_refuse(f"{kind}: unknown field", lambda: M.check({**b, "zz_unknown": "x"}))
    for f, (req, vals) in M.SCHEMA[kind].items():
        if req:
            must_refuse(f"{kind}: without {f}", lambda f=f: M.check({k: v for k, v in b.items() if k != f}))
        if vals is not None:
            must_refuse(f"{kind}: {f} outside its set", lambda f=f: M.check({**b, f: "zz"}))
    must_refuse(f"{kind}: field twice", lambda: M.parse(M.emit(b) + "\n  " + next(k for k in b if k not in ("kind", "id")) + ": x"))
must_refuse("unknown kind", lambda: M.parse("widget x\n  a: b"))
must_refuse("stage outside the policy", lambda: M.check({"kind": "stage", "id": "zzdma", "role": "evaluator"}))
must_refuse("stage with another's role", lambda: M.check({**blocks["stage"], "role": "zz"}))
must_refuse("change outside the grammar", lambda: M.check({**blocks["unit"], "change": "Rules.zz"}))
must_refuse("segment kind outside the taxonomy", lambda: M.check({**blocks["candidate"], "shown": "zz_segment"}))
must_refuse("need about no kind", lambda: M.check({**blocks["need"], "about": "Zz"}))

cfirst = {}
for b in cblocks:
    cfirst.setdefault(b["kind"], b)
for kind, b in sorted(cfirst.items()):
    must_refuse(f"composite {kind}: unknown field", lambda: C.check({**b, "zz_unknown": "x"}))
    for f in C.REQUIRED[kind]:
        must_refuse(f"composite {kind}: without {f}", lambda f=f: C.check({k: v for k, v in b.items() if k != f}))
for f, vals in sorted(C.VALUES.items()):
    k = next((k for k in C.LAYER if f in C.FIELDS[k]), None)
    if k:
        must_refuse(f"composite {k}: {f} outside its set", lambda: C.check({**cfirst[k], f: "zz"}))
must_refuse("composite: unknown kind", lambda: C.parse("widget x\n  a: b"))
must_refuse("composite: row family not in vocab", lambda: C.check({**cfirst["change"], "row": "zz:family"}))
print(f"3. refusals: {refused} of {made} wrong blocks refused")

# 4
tables = {
    "hrl": {k: getattr(M, k) for k in ("SPEC", "NAME", "KINDS", "STAGE_ROLE", "ABLATED_STAGES", "ABLATED_BY_POLICY", "RETIRED_BY_POLICY", "RULE_BLIND_JUDGES", "RULE_BLIND_BY_POLICY", "SEGMENT_KINDS",
                                      "RULE_PROVENANCES", "PREDICATES", "FACTS", "FORMS", "BINDINGS", "GRAMMAR_KINDS",
                                      "GRAMMAR_VERBS", "REQUEST_KINDS", "SCHEMA", "OPTION_FORMS")},
    "composite": {"KINDS": C.KINDS, "LAYER": C.LAYER, "DIRS": C.DIRS, "REQUIRED": C.REQUIRED, "READINGS": C.READINGS,
                  "FIELDS": {k: sorted(v) for k, v in C.FIELDS.items()},
                  "VALUES": {k: sorted(v) for k, v in C.VALUES.items()},
                  "vocab": [[v[c] for c in ("word", "used", "source", "where")] for v in C.V]},
}
digest = {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest() for k, v in tables.items()}
lp = os.path.join(HERE, "LANGUAGE.lock")
if "--update" in sys.argv:
    json.dump(digest, open(lp, "w"), indent=1, sort_keys=True); open(lp, "a").write("\n")
    print(f"4. lock written: {digest}")
else:
    held = json.load(open(lp)) if os.path.exists(lp) else {}
    for k in digest:
        if held.get(k) != digest[k]:
            fail.append(f"lock: the {k} language is not the one locked ({held.get(k, 'none')[:12]} -> {digest[k][:12]}); "
                        f"if the change is meant, run lock.py --update")
    print(f"4. lock: hrl {digest['hrl'][:12]}, composite {digest['composite'][:12]}")
if fail:
    print("\n".join(["", "FAILURES"] + fail)); sys.exit(1)
print("\nthe language is closed and is the one locked")
