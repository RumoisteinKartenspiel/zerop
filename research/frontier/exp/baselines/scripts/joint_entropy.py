"""Adaptive code length of the 3Di+AA pair stream: H(AA,3Di) order 0/1/2 (context = previous pairs), and
H(3Di | AA_i, 3Di_{i-1}, 3Di_{i-2}) + H(AA | AA_{i-1}) style factorizations. Same KT add-1/2 estimator as fs_sizes_entropy.py."""
import sys, math, json
from collections import defaultdict
import numpy as np
D = sys.argv[1]
def read_db(p):
    data = open(p, "rb").read(); out = []
    for line in open(p + ".index"):
        k, off, ln = line.split(); out.append(data[int(off):int(off) + int(ln)].rstrip(b"\x00").rstrip(b"\n").upper())
    return out
aa, ss = read_db(D), read_db(D + "_ss"); R = sum(map(len, aa))
def code(seqs_sym, ctx_fn, A, alpha=0.5):
    cnt = defaultdict(lambda: defaultdict(int)); tot = defaultdict(int); bits = 0.0
    for e, s in enumerate(seqs_sym):
        for i, c in enumerate(s):
            k = ctx_fn(e, i); n = cnt[k][c]; t = tot[k]
            bits -= math.log2((n + alpha) / (t + alpha * A)); cnt[k][c] += 1; tot[k] += 1
    return bits / R
out = {}
pair = [list(zip(a, s)) for a, s in zip(aa, ss)]
g = lambda L, e, i, k: L[e][i - k] if i - k >= 0 else None
out["pair_o0"] = code(pair, lambda e, i: 0, 21 * 21)
out["pair_o1"] = code(pair, lambda e, i: g(pair, e, i, 1), 21 * 21)
out["3Di_given_AAi"] = code(ss, lambda e, i: aa[e][i], 21)
out["3Di_given_AAi_3Di_1_2"] = code(ss, lambda e, i: (aa[e][i], g(ss, e, i, 1), g(ss, e, i, 2)), 21)
out["AA_o0"] = code(aa, lambda e, i: 0, 21)
out["AA_given_3Di_i"] = code(aa, lambda e, i: ss[e][i], 21)
out["AA_given_3Di_i_AA_1"] = code(aa, lambda e, i: (ss[e][i], g(aa, e, i, 1)), 21)
out["3Di_o2"] = code(ss, lambda e, i: (g(ss, e, i, 1), g(ss, e, i, 2)), 21)
out["sum_AA_o0_plus_3Di_given_AAi_3Di12"] = out["AA_o0"] + out["3Di_given_AAi_3Di_1_2"]
out["sum_3Di_o2_plus_AA_given_3Di_i"] = out["3Di_o2"] + out["AA_given_3Di_i"]
print(json.dumps({k: round(v, 4) for k, v in out.items()}, indent=1))
