"""Gates for the read and the replay, on directions with no meaning and text that is in no stake.
Usage: python3 tests/gate_read.py     (exit 0 = every gate passes)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from native import *

E = Engine()
rng = np.random.default_rng(20261207)
texts = [b"Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine.",
         b"The dogs were happy. The big red ball was in the garden, and Tom wanted to play with it all day long. " * 2]
worst = {}
def note(k, v):
    worst[k] = max(worst.get(k, 0.0), float(v))

def orth(n):
    q, _ = np.linalg.qr(rng.standard_normal((D, n)))
    return q.T.astype(np.float32)

for text in texts:
    T = len(text); p = T - 1; xb, yb = ord("a"), ord("e")
    E.clear(); E.forward(text)
    base_states = E.states[:, p].copy(); base_writes = E.writes[:, p].copy()
    lo0 = float(E.logits[p, xb] - E.logits[p, yb])
    for site in range(NS):
        note("replay with nothing set", abs(E.replay(site, xb, yb) - lo0))
    for trial in range(6):
        site = int(rng.integers(0, NS)); r = int(rng.choice([1, 2, 5, 16, 32])); e = float(rng.choice([0.0, 0.1, 0.5, 0.9]))
        S = orth(r); c = (base_states[site] + rng.standard_normal(D)).astype(np.float32)
        E.vecs[:r] = S; E.vecs[r] = c; E.vecs[40] = rng.standard_normal(D).astype(np.float32)
        x = base_states[site].astype(np.float64); S64 = S.astype(np.float64); c64 = c.astype(np.float64)
        want = {OP_READ_SPAN: e * x + (1 - e) * S64.T @ (S64 @ x),
                OP_READ_SPAN_ABOUT: c64 + e * (x - c64) + (1 - e) * S64.T @ (S64 @ (x - c64)),
                OP_REMOVE_SPAN_ABOUT: x - S64.T @ (S64 @ (x - c64))}
        cases = [(OP_READ_SPAN, r, e, 0), (OP_READ_SPAN_ABOUT, r, e, 0), (OP_REMOVE_SPAN_ABOUT, r, 0.0, 0),
                 (OP_ADD, 0, 0.7, 40), (OP_REPLACE, 0, 1.0, 40), (OP_ZERO, 0, 1.0, 0), (OP_SCALE, 0, 0.3, 0)]
        for kind, head, alpha, slot in cases:
            E.clear(); E.forward()                       # the pass the replay starts from: nothing set
            E.op(site, p, kind, head, alpha, slot)
            fast = E.replay(site, xb, yb)
            E.forward()                                  # the same intervention in a full pass
            full = float(E.logits[p, xb] - E.logits[p, yb])
            note("replay against the full pass", abs(fast - full))
            got = E.states[site, p].astype(np.float64)
            if kind in want:
                note("state after the op against the formula", np.abs(got - want[kind]).max() / (np.abs(want[kind]).max() + 1e-9))
            if kind == OP_READ_SPAN:
                note("along the span, unchanged at its own write", np.abs(S64 @ got - S64 @ x).max() / (np.abs(S64 @ x).max() + 1e-9))
            if kind == OP_READ_SPAN_ABOUT:
                note("along the span, unchanged at its own write", np.abs(S64 @ (got - c64) - S64 @ (x - c64)).max() / (np.abs(S64 @ (x - c64)).max() + 1e-9))
            E.clear(); E.forward()
        # R(e) R(e') = R(e e'), and dose 1 changes nothing, and rank 1 is OP_READ
        e2 = 0.4
        for kind in (OP_READ_SPAN, OP_READ_SPAN_ABOUT):
            E.clear(); E.op(site, p, kind, r, e if e > 0 else 0.3, 0); E.op(site, p, kind, r, e2, 0); E.forward()
            twice = E.states[site, p].copy()
            E.clear(); E.op(site, p, kind, r, (e if e > 0 else 0.3) * e2, 0); E.forward()
            note("R(e) R(e') = R(e e')", np.abs(twice - E.states[site, p]).max() / np.abs(twice).max())
            E.clear(); E.forward(); E.op(site, p, kind, r, 1.0, 0)
            note("dose 1 changes nothing", abs(E.replay(site, xb, yb) - lo0))
        E.clear(); E.op(site, p, OP_READ, 0, 0.25, 0); E.forward(); one = E.states[site, p].copy()
        E.clear(); E.op(site, p, OP_READ_SPAN, 1, 0.25, 0); E.forward()
        note("rank 1 is the read about an axis", np.abs(one - E.states[site, p]).max() / np.abs(one).max())
        # the batch call gives what single calls give
        jobs = np.array([[site, OP_READ_SPAN_ABOUT, r, 0.1, 0, site, 0], [site, OP_REMOVE_SPAN_ABOUT, r, 0, 0, site, 0]], dtype=np.float32)
        E.clear(); E.forward(); b = E.replay_batch(jobs, xb, yb)
        E.op(site, p, OP_READ_SPAN_ABOUT, r, 0.1, 0); s1 = E.replay(site, xb, yb)
        note("batch against single", abs(b[0] - s1))
        E.clear()
BARS = {"replay with nothing set": 2e-4, "replay against the full pass": 2e-4, "state after the op against the formula": 2e-5,
        "along the span, unchanged at its own write": 2e-4, "R(e) R(e') = R(e e')": 2e-5, "dose 1 changes nothing": 2e-4,
        "rank 1 is the read about an axis": 2e-5, "batch against single": 1e-6}
ok = True
for k, bar in BARS.items():
    good = worst[k] <= bar
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {k}: worst {worst[k]:.2e} (bar {bar:.0e})")
sys.exit(0 if ok else 1)
