"""The composite language: a system described as parts, routes, changes and claims.

Same surface as the Market 4 language (m4_battery/spec/m4lang.py): a block starts at column 0 with `<kind> <ID>`, its
fields are indented `key: value` lines, `#` starts a comment, a list is comma-separated.

Four layers, one kind each, each answering one question:
  part    what is in it?
  route   what can reach what?
  change  what may change, and on whose word?
  claim   what is said about it, and what backs that?
`system` puts blocks together by id. `gap` is a hole: something a market needs that no text states. `market` says which
layer a market reads and which holes it waits on.

No word here is this file's own unless vocab.tsv says `language`. Every other field name and value is in vocab.tsv with
the text it comes from, and check.py finds it in that text. load() refuses a field or a value that is not there.
"""
import csv, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("part", "route", "change", "claim", "system", "gap", "market")
LAYER = {"part": 1, "route": 2, "change": 3, "claim": 4}
DIRS = {"part": "parts", "route": "routes", "change": "changes", "claim": "claims", "system": "systems"}


class CompError(ValueError):
    pass


def vocab():
    rows = []
    for r in csv.reader((l for l in open(os.path.join(HERE, "vocab.tsv")) if not l.startswith("#")), delimiter="\t"):
        r += [""] * (5 - len(r))
        rows.append(dict(word=r[0], used=r[1], source=r[2], where=r[3], note=r[4]))
    return rows


V = vocab()
FIELDS = {k: {v["word"] for v in V if any(u.strip() in (f"{k}.{v['word']}", f"*.{v['word']}")
                                           for u in v["used"].split(","))} for k in KINDS}
VALUES = {}
for v in V:
    m = re.match(r"(\S+) value$", v["used"]) or re.match(r"(\S+) (relation)$", v["used"])
    if m:
        VALUES.setdefault(m.group(1), set()).add(v["word"])
# fields of the three kinds that describe the description, not the system
FIELDS["system"] |= {"parts", "routes", "changes", "claims"}
FIELDS["gap"] = {"market", "title", "has", "missing", "issue", "row"}
FIELDS["market"] = {"title", "reads", "waits_on", "reading"}
REQUIRED = {"part": ("plain",), "route": ("plain", "from", "to"), "change": ("plain", "row", "of"),
            "claim": ("plain", "about", "by"), "system": ("plain", "parts"),
            "gap": ("market", "row", "title", "missing", "issue"), "market": ("title", "reading")}
READINGS = ("STRONG", "PARTIAL", "NONE")  # the Constitution session's reading of how far the text's names reach


def lst(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def holon_values(cc, key):
    import json
    return set(json.load(open(os.path.join(cc, "formal/vendor/holon/standard/vocabulary.json")))[key])


def parse(text, path="?"):
    blocks, cur = [], None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split(" #", 1)[0].rstrip() if not raw.startswith("#") else ""
        if not line.strip():
            continue
        if not line[0].isspace():
            m = re.match(r"^(%s)\s+(\S+)$" % "|".join(KINDS), line)
            if not m:
                raise CompError(f"{path}:{n}: expected `<{'|'.join(KINDS)}> <ID>`, got {line!r}")
            cur = {"kind": m.group(1), "id": m.group(2), "_at": f"{path}:{n}"}
            blocks.append(cur)
        else:
            m = re.match(r"^\s+([a-z_]+):\s*(.*)$", line)
            if not m or cur is None:
                raise CompError(f"{path}:{n}: expected `key: value` inside a block, got {line!r}")
            if m.group(1) in cur:
                raise CompError(f"{path}:{n}: {m.group(1)} given twice")
            cur[m.group(1)] = m.group(2).strip()
    return blocks


def check(b, cc=None):
    k = b["kind"]
    for f in REQUIRED[k]:
        if f not in b:
            raise CompError(f"{b['_at']}: a {k} has `{f}`")
    for f, val in b.items():
        if f in ("kind", "id", "_at"):
            continue
        if f not in FIELDS[k]:
            raise CompError(f"{b['_at']}: {k} has no field `{f}` (vocab.tsv)")
        if f in VALUES and k in LAYER:
            for x in lst(val):
                x = x.split()[-1] if f == "below" else x
                if x not in VALUES[f]:
                    raise CompError(f"{b['_at']}: `{x}` is not a value of {f} (vocab.tsv)")
        if f == "row" and k in LAYER and val not in VALUES["row"]:
            raise CompError(f"{b['_at']}: `{val}` is not a row family in vocab.tsv")
        if f in ("status", "certificate") and cc and val not in holon_values(cc, f):
            raise CompError(f"{b['_at']}: `{val}` is not a holon {f}")
        if f == "provenance":
            import sys
            sys.path.insert(0, os.path.join(HERE, "../m4_battery/spec"))
            import m4lang
            if val not in m4lang.RULE_PROVENANCES:
                raise CompError(f"{b['_at']}: `{val}` is not a rule provenance")
        if f == "reading" and val not in READINGS:
            raise CompError(f"{b['_at']}: reading is one of {READINGS}")
    return b


def load_all(cc=None):
    blocks = []
    for root, _, files in sorted(os.walk(HERE)):
        for fn in sorted(files):
            if fn.endswith(".comp"):
                p = os.path.join(root, fn)
                bl = parse(open(p).read(), os.path.relpath(p, HERE))
                d = os.path.basename(root)
                for b in bl:
                    if b["kind"] in DIRS and DIRS[b["kind"]] != d:
                        raise CompError(f"{b['_at']}: a {b['kind']} block belongs in {DIRS[b['kind']]}/")
                blocks += [check(b, cc) for b in bl]
    ids = {}
    for b in blocks:
        if (b["kind"], b["id"]) in ids:
            raise CompError(f"{b['_at']}: {b['kind']} {b['id']} already at {ids[(b['kind'], b['id'])]}")
        ids[(b["kind"], b["id"])] = b["_at"]
    return blocks
