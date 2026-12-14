"""Foldseek DB bytes/residue by file + adaptive entropy of 3Di and AA strings (order 0/1/2)."""
import os, sys, math, lzma, json
from collections import defaultdict
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "fs/db/scope40"
def read_db(p):
    data = open(p, "rb").read(); out = []
    for line in open(p + ".index"):
        k, off, ln = line.split(); off, ln = int(off), int(ln)
        out.append(data[off:off + ln])
    return out
aa = [s.rstrip(b"\x00").rstrip(b"\n") for s in read_db(D)]
ss = [s.rstrip(b"\x00").rstrip(b"\n") for s in read_db(D + "_ss")]
N = len(aa); R = sum(map(len, aa)); assert R == sum(map(len, ss))
res = {"n_entries": N, "n_res": R, "mean_L": R / N, "files": {}}
for f in sorted(os.listdir(os.path.dirname(D))):
    if f.startswith(os.path.basename(D)):
        b = os.path.getsize(os.path.join(os.path.dirname(D), f)); res["files"][f] = {"bytes": b, "B_per_res": b / R, "B_per_entry": b / N}
def adaptive_bits(seqs, order, alpha=0.5):
    """Sequential adaptive (KT-style, add-alpha) code length in bits, context = previous `order` symbols in the same entry
    (start-of-entry padded); the model learns over the whole DB in order (what an adaptive arithmetic coder would pay)."""
    syms = sorted(set(b"".join(seqs))); A = len(syms)
    cnt = defaultdict(lambda: np.zeros(256, np.int64)); tot = defaultdict(int); bits = 0.0
    for s in seqs:
        ctx = b"^" * order
        for c in s:
            k = ctx; n = cnt[k][c]; t = tot[k]
            bits -= math.log2((n + alpha) / (t + alpha * A))
            cnt[k][c] += 1; tot[k] += 1
            if order: ctx = (ctx + bytes([c]))[1:]
    return bits, A
for name, seqs in (("3Di", ss), ("AA", aa)):
    r = {}
    for o in (0, 1, 2):
        b, A = adaptive_bits(seqs, o); r[f"order{o}_bits_per_res"] = b / R
    r["alphabet"] = A
    cat = b"\n".join(seqs); r["xz9e_bits_per_res"] = 8 * len(lzma.compress(cat, preset=9 | lzma.PRESET_EXTREME)) / R
    res[name] = r
# joint 3Di+AA pair symbol, order 0 and order 1 (context = previous pair)
pairs = [bytes(x) for x in []]
print(json.dumps(res, indent=1))
