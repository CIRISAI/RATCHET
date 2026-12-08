#!/usr/bin/env python3
"""ABG-1 line W: the holon-method trace engine (native build) against the NumPy reference for the traced object,
at the last position of the reference windows abg_export.py wrote.
Usage: python3 trace_check.py <trace binary> <core.f32> <q> <atoms> <ref.safetensors> <name> <out.json>"""
import json, os, struct, subprocess, sys, tempfile
import numpy as np


def read_st(path):
    raw = open(path, "rb").read(); n = struct.unpack("<Q", raw[:8])[0]; h = json.loads(raw[8:8 + n])
    return {k: np.frombuffer(raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]], np.float32).reshape(v["shape"])
            for k, v in h.items()}


def main():
    binp, core, q, atoms, refp, name, out = sys.argv[1:8]
    r = read_st(refp); ids = r["ref.ids"].astype(np.uint8); want = r[f"ref.{name}"]
    worst, top = 0.0, True
    with tempfile.TemporaryDirectory() as d:
        for w in range(len(ids)):
            open(f"{d}/w", "wb").write(ids[w].tobytes())
            subprocess.run([binp, core, q, atoms, f"{d}/w", str(ids.shape[1]), f"{d}/o"], check=True, capture_output=True)
            got = np.fromfile(f"{d}/o", "<f4").reshape(-1, 256)[-1]
            worst = max(worst, float(np.abs(got - want[w]).max())); top &= bool(got.argmax() == want[w].argmax())
    json.dump(dict(windows=int(len(ids)), max_abs_vs_numpy=worst, top1_all=top), open(out, "w")); print(worst, top)


if __name__ == "__main__":
    main()
