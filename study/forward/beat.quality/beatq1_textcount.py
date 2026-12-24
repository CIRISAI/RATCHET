"""BEATQ-1: the counts PREREG_BEATQ1.md takes from the texts alone (section 0, "The texts, not any model").

Reads two texts and no model:
  SCORE  bytes 80,000,000 to 81,999,999 of TinyStories-train.txt (2,000,000 bytes, sha256 325732e6...d10d7144)
  VALID  TinyStories-valid.txt (19,447,282 bytes, sha256 94e43181...cb38b4)

Usage: python3 beatq1_textcount.py SCORE VALID

Every count below is printed in the order of the plan's section 0. The rules are section 3.1's:
  name      [A-Z][a-z]{2,} as a whole word, at least once in mid-sentence (one space before it, and before that space a
            lower-case letter or a comma)
  windows   stride:0:129:15503 (window w = bytes 129 w .. 129 w + 128)
  whole     a maximal letter run starting at index s >= 1 and ending at e <= 128 (last letter at index <= 127)
  second    a whole name whose same string occurred earlier in the window as a whole token ending at or before s
  first     a whole name whose string does not occur at all in win[0 .. s - 1]
  neither   any other whole name
  cell      (name, (j - 1) // 16) for a letter at index j
The byte-pair table: counts of (b[i], b[i+1]) over VALID, each count plus one half, each row divided by its sum; its
bits a character on SCORE are the mean of -log2 P(s[i+1] | s[i]) over the 1,999,999 transitions of SCORE read as one
stream (the first byte is not scored, and windows play no part).
R5c's second made file: every mention letter costs 1 bit if its name is one of the four commonest names of the text and
4 bits otherwise; F is formed matched by bin only (draft 1's name-blind form) and matched within (name, bin).
"""
import collections
import hashlib
import re
import sys

import numpy as np

S = open(sys.argv[1], 'rb').read()
V = open(sys.argv[2], 'rb').read()
print('score bytes', len(S), 'sha256', hashlib.sha256(S).hexdigest())
print('valid bytes', len(V), 'sha256', hashlib.sha256(V).hexdigest())

words = [(m.start(), m.group()) for m in re.finditer(rb'[A-Za-z]+', S)]
cap = re.compile(rb'[A-Z][a-z]{2,}$')
caps = [w for s, w in words if cap.match(w)]
names = set()
for s, w in words:
    if cap.match(w) and s >= 2 and S[s - 1] == 32 and (97 <= S[s - 2] <= 122 or S[s - 2] == 44):
        names.add(w)
cnt = collections.Counter(w for s, w in words if w in names)
print('whole capitalised words of 3+ letters', len(caps))
print('names', len(names), 'occurrences', sum(cnt.values()), 'commonest', cnt.most_common(4))

N = 15503
W = np.frombuffer(S[:N * 129], np.uint8).reshape(N, 129)
L = ((W >= 65) & (W <= 90)) | ((W >= 97) & (W <= 122))
ins = int((L[:, 1:] & L[:, :-1]).sum())
st = int((L[:, 1:] & (W[:, :-1] == 32)).sum())
print('classes inside', ins, 'start', st, 'other', N * 128 - ins - st, 'all', N * 128)

firsts, seconds = [], []
kinds = collections.Counter()
letters = collections.Counter()
cells = collections.defaultdict(lambda: [0, 0])
for w in range(N):
    win = S[129 * w:129 * w + 129]
    seen = []
    for m in re.finditer(rb'[A-Za-z]+', win):
        s, e, t = m.start(), m.end(), m.group()
        whole = s >= 1 and e <= 128
        if whole and t in names:
            if any(win[a:b] == t for a, b in seen):
                k = 'second'
                seconds.append((t, s, e))
            elif win[:s].find(t) < 0:
                k = 'first'
                firsts.append((t, s, e))
            else:
                k = 'neither'
            kinds[k] += 1
            letters[k] += len(t)
            if k != 'neither':
                for j in range(s, e):
                    cells[(t, (j - 1) // 16)][0 if k == 'first' else 1] += 1
        if whole:
            seen.append((s, e))
print('mentions', dict(kinds), 'letters', dict(letters))
both = [c for c, v in cells.items() if v[0] > 0 and v[1] > 0]
print('distinct names among second mentions', len({t for t, s, e in seconds}))
print('cells with both kinds', len(both), 'second-mention letters in them', sum(cells[c][1] for c in both),
      'of', letters['second'])

top = {n for n, _ in cnt.most_common(4)}
cost = lambda t: 1.0 if t in top else 4.0


def f_binonly():
    b1, b2 = collections.defaultdict(list), collections.defaultdict(list)
    for t, s, e in firsts:
        for j in range(s, e):
            b1[(j - 1) // 16].append(cost(t))
    for t, s, e in seconds:
        for j in range(s, e):
            b2[(j - 1) // 16].append(cost(t))
    ks = [k for k in b2 if k in b1]
    tot = sum(len(b2[k]) for k in ks)
    return sum(len(b2[k]) / tot * (np.mean(b1[k]) - np.mean(b2[k])) for k in ks)


def f_within():
    b1, b2 = collections.defaultdict(list), collections.defaultdict(list)
    for t, s, e in firsts:
        for j in range(s, e):
            b1[(t, (j - 1) // 16)].append(cost(t))
    for t, s, e in seconds:
        for j in range(s, e):
            b2[(t, (j - 1) // 16)].append(cost(t))
    ks = [k for k in b2 if k in b1]
    tot = sum(len(b2[k]) for k in ks)
    return sum(len(b2[k]) / tot * (np.mean(b1[k]) - np.mean(b2[k])) for k in ks)


print('R5c second made file: F by bin only', round(f_binonly(), 6), 'F within (name, bin)', f_within())

c = np.zeros((256, 256))
a = np.frombuffer(V, np.uint8)
np.add.at(c, (a[:-1], a[1:]), 1)
c += 0.5
P = c / c.sum(1, keepdims=True)
s = np.frombuffer(S, np.uint8)
print('byte-pair table bits a character on the scoring text', -np.log2(P[s[:-1], s[1:]]).mean())
