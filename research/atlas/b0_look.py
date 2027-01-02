"""first look at the 0p-Atlas families (CC BY 4.0, Zenodo 25535517) and their overlap with our nodes. usage: b0_look.py ATLAS_DIR"""
import sys, sqlite3, numpy as np, msgpack, zstandard
D = sys.argv[1]; o = np.fromfile(D + "/phylo/atlas_export/family_offsets.u64", "<u8"); b = np.memmap(D + "/phylo/atlas_export/family_blobs.zst", np.uint8, "r"); z = zstandard.ZstdDecompressor()
def fam(j): return msgpack.unpackb(z.decompressobj().decompress(bytes(b[int(o[j]):int(o[j + 1])])), strict_map_key=False)
for j in (5, 40000): print(j, {k: str(v)[:260] for k, v in fam(j).items()})
p = np.fromfile(D + "/phylo/atlas_export/protein_to_family.u32", "<u4"); m = p != 0xffffffff; n = np.bincount(p[m], minlength=78847)
print("placed", m.sum(), "families", (n > 0).sum(), "size quantiles", np.percentile(n, [25, 50, 75, 90, 99, 100]), ">=10", (n >= 10).sum(), ">=100", (n >= 100).sum())
acc = [r[0] for r in sqlite3.connect(f"file:{D}/atlas_data/protein_meta.sqlite?mode=ro", uri=True).execute("select uniprot from proteins order by dom_id")]
ours = {(lambda n: n[3:n.rindex("-F")])(l.split("\t")[1]) for l in open("/dev/shm/zerop_master/atlas/pad.lookup")}; h = np.array([a in ours for a in acc])
print("atlas proteins among our nodes", h.sum(), "of", len(h), "; placed ones", (h & m).sum(), "of", m.sum()); c = np.bincount(p[m & h], minlength=78847); print("families with all members here", ((c == n) & (n > 0)).sum(), ">=2 here", (c >= 2).sum())
