#!/usr/bin/env python3
"""LZ (owner 2026-12-17, "queue both"): gather the union of the 300 queries' K shortlists from the 8 lossy-decoded shards of
the 7.5 M store (shard r = entries with id % 8 == r, position id // 8; zcodec decode output + --seg-out) into one coords.bin
+ seg file for zerop_compact feat-set. Checks every gathered name against afdb50.lookup (row id -> Foldseek key -> name).
usage: lz_subset.py SHARD_DIR K OUT_PREFIX"""
import sys, os, struct, numpy as np
SD, K, OUTP = sys.argv[1], int(sys.argv[2]), sys.argv[3]
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
top = np.load(W + "/phase1/contam/dump50k.2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004@all.npz")["top"][:, :K]
ids = np.unique(top[top >= 0])
if os.environ.get("LZ_MAXID"): ids = ids[ids < int(os.environ["LZ_MAXID"])]   # smoke test only
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
want = {int(keys[i]): int(i) for i in ids}; exp_name = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in want: exp_name[want[int(k)]] = n
print("union", len(ids), "names", len(exp_name), flush=True)
out = open(OUTP + ".coords.bin.tmp", "wb"); seg = open(OUTP + ".seg.tmp", "wb"); out.write(struct.pack("i", len(ids)))
nres = 0; bad = 0; taken = 0
for r in range(8):
    sel = ids[ids % 8 == r] // 8; selset = set(int(x) for x in sel)
    b = np.memmap(f"{SD}/dec{r}.coords.bin", np.uint8, "r"); sg = np.memmap(f"{SD}/dec{r}.seg", np.int32, "r")
    n = struct.unpack("i", bytes(b[:4]))[0]; p = 4; ro = 0
    for e in range(n):
        k = struct.unpack("i", bytes(b[p:p + 4]))[0]; nm = bytes(b[p + 4:p + 4 + k]).decode(); q = p + 4 + k
        L = struct.unpack("i", bytes(b[q:q + 4]))[0]; end = q + 4 + 14 * L
        if e in selset:
            gid = e * 8 + r
            if exp_name.get(gid) != nm: bad += 1
            taken += 1; out.write(bytes(b[p:end])); seg.write(np.asarray(sg[ro:ro + L]).tobytes()); nres += L
        p = end; ro += L
    assert ro == len(sg), (r, ro, len(sg))
    print("shard", r, "entries", n, "taken", len(sel), flush=True)
out.close(); seg.close()
assert bad == 0, f"{bad} name mismatches"
assert taken == len(ids), (taken, len(ids))
os.replace(OUTP + ".coords.bin.tmp", OUTP + ".coords.bin"); os.replace(OUTP + ".seg.tmp", OUTP + ".seg")
print("wrote", OUTP, "entries", len(ids), "residues", nres)
