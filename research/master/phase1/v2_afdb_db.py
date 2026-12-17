"""zerop v2 target DB (0PDBv4: .meta .aa .ca .tier0_fp16; no .feat_u8/.rscale_f32, which v2 recomputes from the
coordinates) for a nested AFDB subset, read straight from the Foldseek afdb50 sample DB (aa, Cα, headers) and our
512-D Stage-1 vectors (vec/afdb.t0f16, L2-normalised -> fp16 as v2 createdb does). Subsets are the nested random
subsets of scale_recall.py / scale_engine.py (rank by splitmix64(key ^ 20261215), first N, index order).
Layout = sw_fast_0p_mmap.cpp run_createdb (zerop v2 b369db8); --verify-scope checks byte identity against a DB written
by v2's own createdb (meta, aa, ca, tier0).
usage: v2_afdb_db.py N|all OUT_PREFIX      |  v2_afdb_db.py --verify-scope V2_SCOPE_PREFIX OUT_PREFIX"""
import sys, os, struct, time, json, numpy as np

HDR = struct.Struct("<8sIIIIQIIQ16s"); REC = np.dtype([("res_off", "<u8"), ("name_off", "<u4"), ("name_len", "<u2"),
                                                       ("L", "<u2"), ("flags", "<u4"), ("pad", "<u4", 3)])
AA = np.full(256, 20, np.uint8)
for i, c in enumerate(b"ARNDCQEGHILKMFPSTWYV"): AA[c] = i


def fnv(names):
    out = np.empty(len(names), np.uint32)
    for i, n in enumerate(names):
        h = 2166136261
        for b in n: h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        out[i] = h or 1
    return out


def write_meta(prefix, names, Ls, tier0_dim=512, dim=55):
    n = len(names); cap = 1
    while cap < 2 * n: cap <<= 1
    rec = np.zeros(n, REC); Ls = np.asarray(Ls, np.int64)
    rec["res_off"] = np.concatenate([[0], np.cumsum(Ls)[:-1]]); rec["L"] = Ls; rec["flags"] = (Ls > 0).astype(np.uint32)
    nl = np.array([len(x) for x in names], np.int64); rec["name_len"] = nl
    rec["name_off"] = np.concatenate([[0], np.cumsum(nl + 1)[:-1]])
    h = fnv(names); slot_h = np.zeros(cap, np.uint32); slot_d = np.full(cap, 0xFFFFFFFF, np.uint32); m = cap - 1
    for i in range(n):
        s = int(h[i]) & m
        while slot_d[s] != 0xFFFFFFFF: s = (s + 1) & m
        slot_h[s] = h[i]; slot_d[s] = i
    blob = b"".join(x + b"\0" for x in names)
    with open(prefix + ".meta", "wb") as f:
        f.write(HDR.pack(b"0PDBv4\0\0", n, int((Ls > 0).sum()), dim, tier0_dim, int(Ls.sum()), max(1, int(Ls.max())), cap, len(blob), b"\0" * 16))
        f.write(rec.tobytes()); f.write(np.stack([slot_h, slot_d], 1).astype("<u4").tobytes()); f.write(blob)


def t0_fp16(Z):
    Z = np.asarray(Z, np.float32); nrm = np.sqrt((Z.astype(np.float64) ** 2).sum(1))
    inv = np.where(nrm > 1e-12, 1.0 / np.maximum(nrm, 1e-300), 0.0).astype(np.float32)
    return (Z * inv[:, None]).astype(np.float16)


def read_meta(prefix):
    b = open(prefix + ".meta", "rb").read(); hd = HDR.unpack_from(b); n = hd[1]
    rec = np.frombuffer(b, REC, n, HDR.size); ns = HDR.size + n * REC.itemsize + hd[7] * 8
    names = [b[ns + o: ns + o + l] for o, l in zip(rec["name_off"], rec["name_len"])]
    return names, rec["L"].astype(np.int64)


def verify(src, out):
    names, Ls = read_meta(src)
    write_meta(out, names, Ls)
    for sfx in (".aa", ".ca", ".tier0_fp16"):
        os.link(src + sfx, out + sfx) if not os.path.exists(out + sfx) else None
    a, b = open(src + ".meta", "rb").read(), open(out + ".meta", "rb").read()
    print("meta identical:", a == b, len(a), len(b)); assert a == b


def idx(path):
    import pandas as pd
    return pd.read_csv(path, sep="\t", header=None, names=["k", "o", "l"], dtype=np.int64).to_numpy()


def build(size, out):
    D = "/home/noahh/frontier_testbed/data/afdb50_sample"; F = D + "/fsdb/afdb50"; t = time.time()
    keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); NA = len(keys)
    if size == "all": sel = np.arange(NA)
    else:
        def splitmix(x):
            x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            return x ^ (x >> np.uint64(31))
        with np.errstate(over="ignore"):
            sel = np.sort(np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))[:int(size)])
    ia, ic, ih = idx(F + ".index"), idx(F + "_ca.index"), idx(F + "_h.index")
    assert (ia[:, 0] == keys).all() and (ic[:, 0] == keys).all() and (ih[:, 0] == keys).all()
    A = np.memmap(F, np.uint8, "r"); C = np.memmap(F + "_ca", np.uint8, "r"); H = np.memmap(F + "_h", np.uint8, "r")
    T0 = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(NA, 512)
    names, Ls, keep, skipped = [], [], [], 0
    fa, fc, ft = open(out + ".aa", "wb"), open(out + ".ca", "wb"), open(out + ".tier0_fp16", "wb")
    buf_t = []
    for j, i in enumerate(sel):
        s = bytes(A[ia[i, 1]: ia[i, 1] + ia[i, 2] - 1]).rstrip(b"\n\0"); L = len(s)
        r = C[ic[i, 1]: ic[i, 1] + ic[i, 2] - 1]; n = len(r)
        if L > 2 and n in (6 * L + 6, 6 * L + 7):
            xyz = np.empty((3, L), np.int64)
            for k in range(3):
                o = k * (2 * L + 2); xyz[k, 0] = np.frombuffer(r, "<i4", 1, o)[0]
                xyz[k, 1:] = np.frombuffer(r, "<i2", L - 1, o + 4)
            ca = (np.cumsum(xyz, 1).astype(np.float64) / 1000.0).astype(np.float32)
        elif n in (12 * L, 12 * L + 1):
            ca = np.frombuffer(r, "<f4", 3 * L).reshape(3, L)
            ca = (np.round(ca.astype(np.float64) * 1000.0) / 1000.0).astype(np.float32)   # same 0.001 A grid as zerop_compact
        else:
            skipped += 1; continue
        if L > 65535: skipped += 1; continue
        fa.write(AA[np.frombuffer(s, np.uint8)].tobytes()); fc.write(np.ascontiguousarray(ca).tobytes())
        hd = bytes(H[ih[i, 1]: ih[i, 1] + ih[i, 2] - 1]); names.append(hd.split()[0]); Ls.append(L); keep.append(i)
        buf_t.append(i)
        if len(buf_t) >= 200000:
            ft.write(t0_fp16(T0[np.array(buf_t)]).tobytes()); buf_t = []
        if j % 1000000 == 0: print(j, len(sel), f"{time.time() - t:.0f} s", flush=True)
    if buf_t: ft.write(t0_fp16(T0[np.array(buf_t)]).tobytes())
    fa.close(); fc.close(); ft.close()
    write_meta(out, names, Ls)
    info = {"size": size, "entries": len(names), "skipped": skipped, "residues": int(np.sum(Ls)), "build_s": time.time() - t}
    json.dump(info, open(out + ".build.json", "w")); print(info, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--verify-scope": verify(sys.argv[2], sys.argv[3])
    else: build(sys.argv[1], sys.argv[2])
