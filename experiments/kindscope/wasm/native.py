"""The engine in `src/lib.rs`, built natively (`cargo build --release`) and called from Python. One engine per process.
Processor only. The buffers are the engine's own memory, seen as NumPy arrays."""
import ctypes, json, os, struct
import numpy as np

D, NH, NL, V, CTX, FF = 192, 4, 6, 256, 256, 768
NS = 1 + 2 * NL
OP_ZERO, OP_ADD, OP_REPLACE, OP_PROJECT_OUT, OP_HEAD_ZERO, OP_SCALE, OP_READ, OP_READ_SPAN, OP_READ_SPAN_ABOUT, OP_REMOVE_SPAN_ABOUT = range(10)
TENSORS = ["wte.weight", "wpe.weight"] + [f"blocks.{i}.{n}" for i in range(NL) for n in (
    "ln1.weight", "ln1.bias", "attn.qkv.weight", "attn.proj.weight", "ln2.weight", "ln2.bias", "mlp.fc.weight",
    "mlp.proj.weight")] + ["ln_f.weight", "ln_f.bias", "head.weight"]
HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "target", "release", "libkindscope_engine.so")
MODEL = os.path.join(HERE, "..", "vendor", "goldworm-v6", "model.safetensors")


def read_safetensors(path):
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    out = {}
    for name, t in head.items():
        if name == "__metadata__":
            continue
        assert t["dtype"] == "F32", name
        a, b = t["data_offsets"]
        out[name] = np.frombuffer(raw, dtype="<f4", count=(b - a) // 4, offset=8 + n + a)
    return out


class Engine:
    def __init__(self, so=SO, model=MODEL):
        L = self.L = ctypes.CDLL(so)
        f32p, u8p, i32, f32 = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int32, ctypes.c_float
        for name, res, args in [
            ("ks_init", i32, []), ("ks_weight_ptr", f32p, [i32]), ("ks_weight_len", i32, [i32]), ("ks_sync", None, [i32]),
            ("ks_tokens_ptr", u8p, []), ("ks_vecs_ptr", f32p, []), ("ks_vecs_len", i32, []), ("ks_ops_clear", None, []),
            ("ks_op", None, [i32, i32, i32, i32, f32, i32]), ("ks_forward", None, [i32]), ("ks_logits_ptr", f32p, []),
            ("ks_writes_ptr", f32p, []), ("ks_states_ptr", f32p, []), ("ks_gwrites_ptr", f32p, []),
            ("ks_targets_clear", None, []), ("ks_target", None, [i32, i32, f32]), ("ks_backward", None, []),
            ("ks_replay_last", f32, [i32, i32, i32]), ("ks_replay_batch", None, [f32p, i32, i32, i32, f32p])]:
            fn = getattr(L, name)
            fn.restype, fn.argtypes = res, args
        assert L.ks_init() == len(TENSORS)
        tensors = read_safetensors(model)
        for i, name in enumerate(TENSORS):
            n = L.ks_weight_len(i)
            assert tensors[name].size == n, name
            np.ctypeslib.as_array(L.ks_weight_ptr(i), (n,))[:] = tensors[name]
        L.ks_sync(-1)
        arr = np.ctypeslib.as_array
        self.tokens = arr(L.ks_tokens_ptr(), (CTX,))
        self.vecs = arr(L.ks_vecs_ptr(), (L.ks_vecs_len() // D, D))
        self.logits = arr(L.ks_logits_ptr(), (CTX, V))
        self.writes = arr(L.ks_writes_ptr(), (NS, CTX, D))
        self.states = arr(L.ks_states_ptr(), (NS, CTX, D))
        self.gwrites = arr(L.ks_gwrites_ptr(), (NS, CTX, D))
        self.T = 0
        self._f32p = f32p

    def forward(self, data=None):
        if data is not None:
            self.T = min(len(data), CTX)
            self.tokens[:self.T] = np.frombuffer(bytes(data[:self.T]), dtype=np.uint8)
        self.L.ks_forward(self.T)

    def clear(self):
        self.L.ks_ops_clear()

    def op(self, site, pos, kind, head=0, alpha=1.0, slot=0):
        self.L.ks_op(site, pos, kind, head, alpha, slot * D)

    def backward(self, targets):
        self.L.ks_targets_clear()
        for pos, byte, coef in targets:
            self.L.ks_target(pos, byte, coef)
        self.L.ks_backward()

    def replay(self, frm, xb, yb):
        return float(self.L.ks_replay_last(frm, xb, yb))

    def replay_batch(self, jobs, xb, yb):
        """jobs: (n, 7) float32 rows of site, kind, rank, dose, slot, from, 0 (slot in vectors, not floats)."""
        j = np.ascontiguousarray(jobs, dtype=np.float32).copy()
        j[:, 4] *= D
        out = np.empty(len(j), dtype=np.float32)
        self.L.ks_replay_batch(j.ctypes.data_as(self._f32p), len(j), xb, yb, out.ctypes.data_as(self._f32p))
        return out
