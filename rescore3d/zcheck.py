"""loader output against Foldseek's own padded database, entry by entry; writes a prefilter result with the new keys. usage: zcheck.py NEWPREFIX OLDPREFIX OLD_KEY2ID.u32 PREF_IN PREF_TSV_OUT"""
import sys, numpy as np
n, o, ok, pi, po = sys.argv[1:]; idx = lambda f: np.fromstring(open(f).read(), dtype=np.int64, sep=" ").reshape(-1, 3)
a = np.fromfile(n + ".key2id.u32", np.uint32); b = np.fromfile(ok, np.uint32); ia = {}; order = np.argsort(a); m = order[np.searchsorted(a[order], b)]; assert (a[m] == b).all()   # old key -> new key
for sfx, name in (("_ss", "3Di"), ("", "amino acids")):
    x, y = np.memmap(n + sfx, np.uint8, "r"), np.memmap(o + sfx, np.uint8, "r"); ix, iy = idx(n + sfx + ".index"), idx(o + sfx + ".index"); assert (ix[:, 0] == np.arange(len(ix))).all() and (iy[:, 0] == np.arange(len(iy))).all()
    L = iy[:, 2] - 2; assert (ix[m, 2] - 2 == L).all(); bad = 0; badr = 0; ex = []
    for k in range(len(L)):
        p, q, l = ix[m[k], 1], iy[k, 1], L[k]
        if x[p:p + l].tobytes() != y[q:q + l].tobytes(): bad += 1; badr += int((x[p:p + l] != y[q:q + l]).sum()); ex.append((k, l))
    print(name, "entries", len(L), "different entries", bad, "different residues", badr, ex[:5], flush=True)
i = np.fromstring(open(pi + ".index").read(), dtype=np.int64, sep=" ").reshape(-1, 3); d = open(pi, "rb").read()
with open(po, "w") as f:
    for q, s, l in i:
        for r in d[s:s + l - 1].decode().splitlines(): t = r.split("\t"); f.write(f"{q}\t{m[int(t[0])]}\t{t[1]}\t{t[2]}\n")
