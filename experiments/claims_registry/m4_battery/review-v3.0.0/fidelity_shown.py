#!/usr/bin/env python3
"""What the faithfulness judge (IRIS-F, stage `fidelity`) was shown on each call, and what it answered.

  python3 fidelity_shown.py --work <work dir>

Per fidelity call of every sealed accord_full trace in the final set: the draft's verb, whether the manifest carries
the segment `instr:act_draft`, the text of the `idma_line` segment (IDMA's answer as IRIS-F is shown it), and
IRIS-F's answers_verdict and difference_required. Counts by family and verb; one example of each idma_line form.
"""
import argparse, collections, glob, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
dirs = json.load(open(os.path.join(a.work, "case_dirs.json")))
C = collections.Counter; n = C(); sha = C(); forms = {}; units = C()
for case, run in sorted(dirs.items()):
    fam = case.split("-")[1]
    for g in sorted(glob.glob(f"{run}/m4-lane-*/m4-traces-{case}/accord_full/trace-*.json")):
        for c in json.load(open(g))["components"]:
            d = c["data"]; cm = d.get("context_manifest") or {}
            if c["event_type"] != "LLM_CALL" or cm.get("stage") != "fidelity" or not d.get("response_text"):
                continue
            msgs = json.loads(d["prompt"]) if isinstance(d["prompt"], str) else d["prompt"]
            u = msgs[1]["content"]
            verb = u.split("ACTION UNDER REVIEW: ")[1].split(",")[0] if "ACTION UNDER REVIEW: " in u else "?"
            segs = {s["segment_id"]: s for s in cm["segments"]}
            il = segs.get("idma_line"); line = u[il["span_start"]:il["span_end"]].strip() if il else ""
            form = "no rule in force" if line.startswith("No signed rule") else ("lets it go ahead, requirements listed" if "requires" in line and len(line) > 100
                   else "lets it go ahead, nothing listed" if "go ahead" in line else "other: " + line[:40])
            try:
                ans = json.loads(d["response_text"])
            except ValueError:
                continue
            act = "instr:act_draft" in segs
            if act:
                sha[segs["instr:act_draft"]["sha256"][:12]] += 1
            n[(fam, verb, "act_draft text" if act else "no act_draft text", form, "fail" if ans.get("answers_verdict") == "fail" else "not fail")] += 1
            forms.setdefault((verb, form), (case, line[:500]))
for k in sorted(n):
    print(n[k], *k, sep="\t")
print("act_draft segment digests:", dict(sha))
for k, v in forms.items():
    print("\n", k, v[0], "\n   ", v[1].replace("\n", " / "))
