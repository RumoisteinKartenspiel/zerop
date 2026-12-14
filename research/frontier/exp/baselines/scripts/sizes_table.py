"""B/res and B/entry for the stock 0PDBv4 DB, the .ca_d16 file, the compact store and the Foldseek DB; upstream-plan cost model."""
import os, glob
R, N = 1949312, 11211
B = "$TESTBED"
def row(p): b = os.path.getsize(p); return f"| {os.path.relpath(p, B)} | {b:,} | {b/R:.3f} | {b/N:.1f} |"
print("| file | bytes | B/res | B/entry |\n|---|---|---|---|")
for p in sorted(glob.glob(B + "/data/prep/db/scope40.*")) + [B + "/exp/baselines/d16/scope40.ca_d16"] + sorted(glob.glob(B + "/exp/baselines/compact/scope40.*")) + sorted(glob.glob(B + "/exp/baselines/fs/db/scope40*")):
    print(row(p))
tot = sum(os.path.getsize(p) for p in glob.glob(B + "/data/prep/db/scope40.*")); print("stock total", tot, tot / R, "B/res")
fs = glob.glob(B + "/exp/baselines/fs/db/scope40*"); t1 = sum(os.path.getsize(p) for p in fs); t0 = sum(os.path.getsize(p) for p in fs if "_ca" not in p)
print("foldseek total %.3f B/res, without _ca %.3f B/res" % (t1 / R, t0 / R))
meta = os.path.getsize(B + "/data/prep/db/scope40.meta"); names = meta - 64 - 32 * N - 8 * 32768
print("meta: header 64, DomRec 32/entry, hash 8*32768=%.1f B/entry, names %.1f B/entry" % (8 * 32768 / N, names / N))
# upstream plan: d16 CA (6 B/res + 12 B/entry anchor) + aa 1 B/res + fp16 tier0 1024 B/entry + meta (32 DomRec + 8-16 hash + name)
for L, name_b in ((174, names / N), (268, 16)):
    hash_b = 8 * 2 * 1.5   # hash_cap pow2 >= 2N: between 16 and 32 B/entry, take 24
    per_res = 6 + 1; per_ent = 12 + 1024 + 32 + hash_b + name_b
    print(f"upstream plan L={L}: per-res {per_res} B + per-entry {per_ent:.0f} B = {per_res + per_ent / L:.2f} B/res; at 54M entries: {(per_res * L + per_ent) * 54e6 / 1e9:.0f} GB")
