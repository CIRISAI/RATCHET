#!/usr/bin/env python3
"""Write the story scenarios into the HSL register: one thing per scenario of `fold_scenarios.json`, and their cut.

A scenario is a kind of place in a story where one of several words comes next. Each of its word pairs is a view and
has one reader (the model's next byte where the two spellings part). The read of all its readers together is declared
with its joint not measured; a stake measures it. Nothing here is read from the model.

Usage: python3 fold_register.py            (run from experiments/kindscope; rewrites the kindscope.story.* statements)"""
import glob, hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
REG = os.path.join(HERE, "..", "claims_registry", "hsl", "registry")
REL = "experiments/kindscope/"
CUT = "kindscope.goldworm_answer_place"
CUT_DEF = "PREREG_FOLD2.md"
STATED = {"path": REL + "PREREG_READ1.md", "quote": "The answer is the next byte: X[k] or Y[k]."}


def words(ws):
    return ", ".join(ws[:-1]) + " or " + ws[-1]


def main():
    scen = json.load(open(os.path.join(HERE, "fold_scenarios.json")))
    lines = open(os.path.join(HERE, "fold_scenarios.json")).read().split("\n")
    line_of = {json.loads(l.rstrip(","))["scenario"]: l.rstrip(",") for l in lines if l.startswith('{"scenario"')}
    for old in glob.glob(os.path.join(REG, "kindscope.story.*.json")):
        os.remove(old)
    digest = hashlib.sha256(open(os.path.join(HERE, CUT_DEF), "rb").read()).hexdigest()
    cut = {
        "spec": "ciris/hsl/0", "statement": "cut", "id": CUT,
        "name": "GoldWorm v6 at the place where an answer is written, read after step 12 about the reader's own average state",
        "plain": "One forward pass at the byte where two words' spellings part, grouped as the embedding and six blocks (a look-back "
                 "and a rewrite each). A read under this cut is made on the state after step 12, the last look-back, and is "
                 "about the average state of that reader's own places. A different step, a different place (the place where the "
                 "choice waits) or a different average is a different cut.",
        "kind": "grouping",
        "cycles": [{"id": "forward", "length": 13,
                    "unit": "a write to the state: 1 the embedding, then a look-back and a rewrite for each of six blocks"}],
        "groups": {"cycle": "forward", "parts": [[1]] + [[2 * i, 2 * i + 1] for i in range(1, 7)]},
        "definition": [{"path": REL + CUT_DEF, "digest": {"alg": "sha-256", "value": digest}}],
        "not_claimed": ["That a read under this cut holds at the place where the choice waits, at another step, or about another "
                        "average state. Each is another cut and is not measured here."]}
    json.dump(cut, open(os.path.join(REG, CUT + ".cut.json"), "w"), indent=1, ensure_ascii=False)
    for s in scen["scenarios"]:
        ws, pairs = s["words"], s["pairs"]
        vid = lambda p: p.replace("/", "_or_").replace("'", "")
        readers = [{"id": "next_byte." + vid(p), "kind": "target", "stated": STATED, "reads": [vid(p)],
                    "position": {"cycle": "forward", "at": 12}, "acts": "none"} for p in pairs]
        reads = [{"id": p.replace("/", " or "), "cut": CUT, "readers": [r], "joint": {"is": "single"}} for p, r in zip(pairs, readers)]
        if len(pairs) > 1:
            reads.append({"id": "all", "cut": CUT, "readers": readers, "order": {"among": "not_stated"}, "joint": {"is": "not_measured"}})
        thing = {
            "spec": "ciris/hsl/0", "id": "kindscope.story." + s["scenario"],
            "name": "a place in a story where " + words(ws) + " comes next",
            "plain": f"A kind of place in the children's stories: the next word is one of {len(ws)} words that stand after the same "
                     f"words and before the same words or marks ({words(ws)}). Its {len(pairs)} choice{'s are' if len(pairs) > 1 else ' is'} "
                     "the word pairs the text mining joined. Each choice has one reader: the model's next byte where the two "
                     "spellings part. Found from the text alone; what the model's state holds for it is for a stake to measure.",
            "status": "declared", "standing": "input",
            "carrier": {"state": "the 192-wide state after step 12 at the byte where the two spellings part"},
            "step": {"kind": "declared"},
            "below": [{"id": "kindscope.goldworm", "relation": "context", "reach": {"kind": "not_stated"}}],
            "source": [{"path": REL + "fold_scenarios.json", "quote": line_of[s["scenario"]]},
                       {"path": REL + "fold_mine.py", "quote": "Two words are a pair when each is"}],
            "views": [{"id": vid(p), "reads": "which of the two words " + p.replace("/", " and ") + " comes next, as the state holds it "
                       "where their spellings part"} for p in pairs],
            "reads": reads,
            "certificates": [{"kind": "none"}],
            "not_claimed": ["That the words of this scenario mean alike. They stand in the same places; nothing else is claimed.",
                            "Any joint among this scenario's choices or with another scenario's. Which scenarios the stories "
                            "decide together is counted from the text in fold_scenarios.json and is not a reading of the model.",
                            "The place where the choice waits, before the answer's first byte. It is not measured."]}
        json.dump(thing, open(os.path.join(REG, f"kindscope.story.{s['scenario']}.json"), "w"), indent=1, ensure_ascii=False)
    print(len(scen["scenarios"]), "scenarios and the cut written")


if __name__ == "__main__":
    main()
