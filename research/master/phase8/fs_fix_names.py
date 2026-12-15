"""Fix the AFDB target names of Foldseek runs on the nested subsets (0.5 M, 5 M). Found 2026-12-15 22:30: in those
databases `createsubdb` subset the sequence/structure data but the header DB kept all 7.5 M entries, so after `concatdbs`
the data key 11211 + i (i-th subset entry in key order) points to the header of the i-th entry of the FULL database.
Hits are real (the search ran on the right 0.5 M entries; SCOPe targets come first and are named correctly, so all
SCOPe-label recall numbers stand), but AFDB target names are wrong. Mapping: wrong name = name of the i-th key of the
full header index; right name = name of the i-th key of the subset key list. usage: fs_fix_names.py IN.tsv OUT.tsv KEYS"""
import sys, os, numpy as np
D = "/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50"
inp, out, kf = sys.argv[1:4]
sub = np.loadtxt(kf, dtype=np.int64)
full = np.array([int(l.split("\t", 1)[0]) for l in open(D + "_h.index")], np.int64)
need = set(full[:len(sub)].tolist()) | set(sub.tolist())
k2n = {}
for l in open(D + ".lookup"):
    k, n, _ = l.split("\t")
    if int(k) in need: k2n[int(k)] = n
fix = {k2n[int(a)]: k2n[int(b)] for a, b in zip(full[:len(sub)], sub)}
n = bad = 0
with open(out + ".tmp", "w") as f:
    for l in open(inp):
        p = l.split("\t")
        if p[1].startswith("AF-"):
            n += 1
            if p[1] in fix: p[1] = fix[p[1]]
            else: bad += 1
        f.write("\t".join(p))
os.replace(out + ".tmp", out); print(f"{inp}: {n} AFDB hits renamed, {bad} without mapping")
