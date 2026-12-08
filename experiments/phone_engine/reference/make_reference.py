#!/usr/bin/env python3
"""CAL-Q1 reference: Qwen3.5-0.8B's own implementation (transformers, pinned) in float32 on the processor.

Writes, per text: the token ids, the logits at every position (float32), the state after every layer at the last
position, and the logits of the last token computed again by single-token decoding with the cache (which takes the
recurrent path of the linear-attention layers instead of the chunked one).

Usage: python3 make_reference.py <model_dir> <prompts.json> <out_dir>
"""
import hashlib, json, os, sys
import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

torch.manual_seed(0)
torch.set_num_threads(max(1, os.cpu_count() or 1))
mdir, ppath, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(mdir)
model = Qwen3_5ForConditionalGeneration.from_pretrained(mdir, dtype=torch.float32).eval()
lm = model.model.language_model
P = json.load(open(ppath))
items = [(t["id"], t["text"]) for t in P["texts"]]
for c in P["chat"]:
    items.append((c["id"], tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True)))
index = {}
with torch.no_grad():
    for name, text in items:
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        o = model(input_ids=ids, output_hidden_states=True)
        logits = o.logits[0].float().numpy()
        hs = np.stack([h[0, -1].float().numpy() for h in o.hidden_states])     # embedding, then after each layer
        # the same last token by single-token decoding with the cache
        n = ids.shape[1]
        pre = model(input_ids=ids[:, :n - 1], use_cache=True)
        step = model(input_ids=ids[:, n - 1:], cache=pre.cache if hasattr(pre, "cache") else pre.past_key_values, use_cache=True)
        dec = step.logits[0, -1].float().numpy()
        np.save(os.path.join(out, f"{name}.ids.npy"), ids[0].numpy().astype(np.int32))
        np.save(os.path.join(out, f"{name}.logits.npy"), logits.astype(np.float32))
        np.save(os.path.join(out, f"{name}.hidden_last.npy"), hs.astype(np.float32))
        np.save(os.path.join(out, f"{name}.decode_last.npy"), dec.astype(np.float32))
        index[name] = dict(text=text, n_tokens=int(n), top1_last=int(logits[-1].argmax()),
                           decode_vs_full_maxabs=float(np.abs(dec - logits[-1]).max()))
        print(name, index[name]["n_tokens"], index[name]["top1_last"], index[name]["decode_vs_full_maxabs"], flush=True)
import transformers
index["_env"] = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__)
json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1, ensure_ascii=False)
with open(os.path.join(out, "SHA256SUMS"), "w") as f:
    for fn in sorted(os.listdir(out)):
        if fn != "SHA256SUMS":
            f.write(hashlib.sha256(open(os.path.join(out, fn), "rb").read()).hexdigest() + "  " + fn + "\n")
