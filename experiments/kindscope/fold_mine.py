"""Pairs of words that stand in the same places in the stories. Text only.
A word's places are (the word before, what follows: a word or one punctuation byte). Two words are a pair when each is
among the other's three nearest by the cosine of their place counts, neither is the start of the other, and each occurs
at least MIN times in each half of the 16 MB slice."""
import re, sys, json, collections, math
text = open(sys.argv[1], 'rb').read()
MIN = 700
tok = re.compile(rb"[A-Za-z']+|[.,!?\"\n]")
halves = [(0, 8_000_000), (8_000_000, 16_000_000)]
cnt = [collections.Counter(), collections.Counter()]
frames = collections.defaultdict(collections.Counter)
for h, (lo, hi) in enumerate(halves):
    prev2 = prev = None
    for m in tok.finditer(text, lo, hi):
        w = m.group()
        if prev is not None and prev2 is not None and prev[0].isalpha() and text[prev[1] - 1:prev[1]] == b' ' and prev[0].islower():
            cnt[h][prev[0]] += 1
            frames[prev[0]][(prev2[0].lower(), w.lower())] += 1
        prev2, prev = prev, (w, m.start())
words = [w for w in cnt[0] if cnt[0][w] >= MIN and cnt[1][w] >= MIN]
print(len(words), 'words with', MIN, 'or more in each half', file=sys.stderr)
norm = {w: math.sqrt(sum(v * v for v in frames[w].values())) for w in words}
inv = collections.defaultdict(list)
for w in words:
    for f, v in frames[w].items():
        inv[f].append((w, v))
dots = collections.defaultdict(float)
for f, lst in inv.items():
    if len(lst) > 1:
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                dots[(a[0], b[0]) if a[0] < b[0] else (b[0], a[0])] += a[1] * b[1]
nn = collections.defaultdict(list)
for (a, b), d in dots.items():
    c = d / (norm[a] * norm[b])
    if a.startswith(b) or b.startswith(a):
        continue
    nn[a].append((c, b)); nn[b].append((c, a))
top = {w: [b for c, b in sorted(nn[w], reverse=True)[:3]] for w in words}
pairs = sorted({tuple(sorted((a, b))) for a in words for b in top[a] if a in top.get(b, [])})
out = []
for a, b in pairs:
    c = dots[(a, b)] / (norm[a] * norm[b])
    out.append({"x": a.decode(), "y": b.decode(), "cos": round(c, 3), "n": [cnt[0][a] + cnt[1][a], cnt[0][b] + cnt[1][b]]})
out.sort(key=lambda r: -r["cos"])
json.dump(out, open(sys.argv[2], 'w'), indent=0)
print(len(out), 'pairs', file=sys.stderr)
print(' | '.join(f"{r['x']}/{r['y']} {r['cos']:.2f}" for r in out))
