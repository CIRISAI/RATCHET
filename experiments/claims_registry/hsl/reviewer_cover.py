#!/usr/bin/env python3
"""What a reviewer of a finished task has to be shown, computed from the HSL agent model.

  python3 reviewer_cover.py [registry/agent3.agent.json] [reviewer read id, default tkaspdma]

A reviewer answers about what the agent did. Every stage that shaped the action read some of the agent's sources;
a source one of them read and the reviewer is not shown is a reason for the action the reviewer cannot see. So the
reviewer's read has to cover the union of the sources the other stages read. A source is a view the pipeline did
not write: not a stage's output (`dma_output.*`), not the draft, not veto feedback, and in full, not as a stub.
Prints each source, which stages read it, and whether the reviewer is shown it. Exit 1 when one is not covered.
"""
import json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
model = json.loads(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "registry/agent3.agent.json").read_text())
reviewer = sys.argv[2] if len(sys.argv) > 2 else "tkaspdma"


def source(view):
    return not (view.startswith("dma_output") or view in ("draft", "conscience_feedback") or view.endswith(".stub"))


single = {r["id"]: r["readers"][0] for r in model["reads"] if len(r["readers"]) == 1 and r["readers"][0]["id"] == r["id"]}
if reviewer not in single:
    sys.exit(f"no single read named {reviewer} in the model")
shown = set(single[reviewer]["reads"])
missing = 0
print(f"{model['id']}: sources read by the stages that shape an action, and whether {reviewer} is shown them")
for view in [v["id"] for v in model["views"] if source(v["id"])]:
    readers = [s for s, r in single.items() if s != reviewer and view in r["reads"]]
    if not readers:
        continue
    covered = view in shown
    missing += not covered
    print(f"  {'shown    ' if covered else 'NOT SHOWN'} {view:22} read by {', '.join(readers)}")
written = sorted(v for v in shown if not source(v))
print(f"  the pipeline's own products shown to {reviewer}: {', '.join(written) or 'none'}")
print(f"{missing} source(s) not shown")
sys.exit(1 if missing else 0)
