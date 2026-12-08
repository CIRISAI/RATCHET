#!/usr/bin/env python3
"""ABG-1: write GEN-1's saved objects and PATH-1's router in the layouts the Rust A/B reads, and the NumPy reference
logits every arm must reproduce (last position of fixed 128-byte windows).
Usage: python3 abg_export.py <gen1 objects.npz> <ref_text> <out_objects.safetensors> <out_ref.safetensors> [--windows 6]"""
import json, struct, sys
import numpy as np
import gen1 as G
from path1 import B, NL, D, FF, ln, gelu, windows, PROJ_NORM
import path1 as P


def write(path, tensors):
    head, off, blobs = {}, 0, []
    for k, v in tensors.items():
        v = np.ascontiguousarray(v, dtype=np.float32); b = v.tobytes()
        head[k] = dict(dtype="F32", shape=list(v.shape), data_offsets=[off, off + len(b)]); off += len(b); blobs.append(b)
    h = json.dumps(head).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h)
        for b in blobs:
            f.write(b)


def main():
    z = np.load(sys.argv[1]); nw = int(sys.argv[sys.argv.index("--windows") + 1]) if "--windows" in sys.argv else 6
    out, objs = {}, {}
    names = sorted({k.split(".")[0] for k in z.files if k.startswith(("live_", "static_", "traced_"))})
    for name in names + ["plant"]:
        src = "live_32" if name == "plant" else name
        objs[name] = []
        for l in range(NL):
            traced = f"{src}.{l}.Az" in z.files
            p = {k: z[f"{src}.{l}.{k}"].astype(np.float32) for k in ("U", "V", "S", "S2") + (("Az", "Ay") if traced else ("Z", "Y"))}
            if traced:   # the reference generates the codes by the same rule the engine runs live
                atoms = p["Az"].shape[0]
                for side, k, ak in ((0, "Z", "Az"), (1, "Y", "Ay")):
                    idx, sg = G.trace_rule(l, side, atoms); c = sg[:, 0, None] * p[ak][idx[:, 0]]
                    for j in range(1, 4):
                        c = c + sg[:, j, None] * p[ak][idx[:, j]]
                    p[k] = c
                out.update({f"{name}.{l}.az": p["Az"], f"{name}.{l}.ay": p["Ay"]})
            if name == "plant":
                p["Z"] = p["Z"][z[f"perm.{l}.z"]]; p["Y"] = p["Y"][z[f"perm.{l}.y"]]
            objs[name].append(p)
            out.update({f"{name}.{l}.ut": p["U"].T, f"{name}.{l}.s": p["S"], f"{name}.{l}.s2": p["S2"], f"{name}.{l}.v": p["V"]})
            if not traced:
                out.update({f"{name}.{l}.z": p["Z"], f"{name}.{l}.y": p["Y"]})
    skip = []
    for l in range(NL):
        R = z[f"router.{l}"].astype(np.float64)
        U, S, Vt = np.linalg.svd(R, full_matrices=False)
        A, Bm = (U[:, :32] * S[:32]).astype(np.float32), Vt[:32].astype(np.float32)
        mu = z[f"mu.{l}"].astype(np.float32)
        skip.append(dict(A=A, Bm=Bm, mu=mu))
        out.update({f"skip.{l}.at": A.T, f"skip.{l}.bm": Bm, f"skip.{l}.pnorm": PROJ_NORM[l],
                    f"skip.{l}.mu": mu, f"skip.{l}.mpmu": B[l]["mp"] @ mu})
    write(sys.argv[3], out)
    if "--core" in sys.argv:   # each traced object as one flat f32 core, in trace_engine::layout() order
        cdir = sys.argv[sys.argv.index("--core") + 1]
        for name in [n for n in names if n.startswith("traced_")]:
            parts = [P.WTE, P.WPE, P.LNF[0], P.LNF[1]]
            for l in range(NL):
                b = B[l]
                parts += [b["ln1w"], b["ln1b"], b["qkv"], b["proj"], b["ln2w"], b["ln2b"],
                          out[f"{name}.{l}.ut"], out[f"{name}.{l}.s"], out[f"{name}.{l}.s2"], out[f"{name}.{l}.v"],
                          out[f"{name}.{l}.az"], out[f"{name}.{l}.ay"]]
            np.concatenate([np.ascontiguousarray(x, np.float32).ravel() for x in parts]).astype("<f4").tofile(f"{cdir}/{name}.core.f32")
    # references
    text = open(sys.argv[2], "rb").read()
    ws = windows(text, nw, np.random.default_rng(99))[0]
    ref = {"ref.ids": np.stack([np.frombuffer(w, np.uint8).astype(np.float32) for w in ws])}

    NH, HD = P.NH, P.HD

    def run(w, mlp):
        """the whole window with `mlp(l, xh_rows, h_rows)` computing every block's MLP at EVERY position (as the
        decoder does); returns the last position's logits"""
        x = P.WTE[np.frombuffer(w, dtype=np.uint8)] + P.WPE[:len(w)]
        t = len(w); mask = np.triu(np.full((t, t), -np.inf, dtype=np.float32), 1)
        for l, b in enumerate(B):
            h = ln(x, b["ln1w"], b["ln1b"]); qkv = h @ b["qkv"].T
            q, k, v = (qkv[:, i * D:(i + 1) * D].reshape(t, NH, HD).transpose(1, 0, 2) for i in range(3))
            sc = q @ k.transpose(0, 2, 1) / np.sqrt(HD) + mask
            sc = np.exp(sc - sc.max(-1, keepdims=True)); sc /= sc.sum(-1, keepdims=True)
            x = x + (sc @ v).transpose(1, 0, 2).reshape(t, D) @ b["proj"].T
            x = x + mlp(l, ln(x, b["ln2w"], b["ln2b"]), h)
        return ln(x[-1], *P.LNF) @ P.WTE.T

    def objf(p):
        def f(l, xh, h):
            q = p[l]; u = (xh @ q["U"]) * (1 + xh @ q["S"].T); a = gelu(u @ q["Z"].T)
            return ((a @ q["Y"]) * (1 + xh @ q["S2"].T)) @ q["V"].T
        return f

    def skipf(mean_fill):
        def f(l, xh, h):
            hb = np.concatenate([h, np.ones((len(h), 1), np.float32)], 1)
            sc = np.clip((hb @ skip[l]["A"]) @ skip[l]["Bm"], 0, None) * PROJ_NORM[l]
            k = int(round(0.6 * FF)); keep = np.zeros_like(sc)
            np.put_along_axis(keep, np.argsort(-sc, 1)[:, :k], 1, 1)
            g = gelu(xh @ B[l]["fc"].T)
            g = g * keep + (skip[l]["mu"] * (1 - keep) if mean_fill else 0)
            return g @ B[l]["mp"].T
        return f
    arms = {"dense": lambda l, xh, h: gelu(xh @ B[l]["fc"].T) @ B[l]["mp"].T, **{n: objf(o) for n, o in objs.items()},
            "skip_0.6": skipf(False), "skipmean_0.6": skipf(True)}
    for name, f in arms.items():
        ref[f"ref.{name}"] = np.stack([run(w, f) for w in ws])
    write(sys.argv[4], ref)
    print("wrote", len(out), "object tensors;", len(ref), "references")


if __name__ == "__main__":
    main()
