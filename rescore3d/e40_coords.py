"""E40 step 1: original C-alpha coordinates (foldseek's stored values) of all string-search candidates of query sets A and B, as coords.bin parts for zcodec. usage: e40_coords.py OUTDIR"""
import sys, struct, numpy as np, multiprocessing as mp
B = "/home/noahh/frontier_testbed/ram_backup/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50"; O = sys.argv[1]; NP = 24
def ix(p): a = np.fromstring(open(p).read(), dtype=np.int64, sep=" ").reshape(-1, 3); return a[np.argsort(a[:, 0], kind="stable")]
def part(i):
    ca = np.memmap(D + "_ca", np.uint8, "r"); sq = np.memmap(D, np.uint8, "r"); rows = R[i::NP]; out = open(f"{O}/p{i}.bin", "wb"); n = 0; buf = []
    for name, o, l, so, sl in rows:
        s = bytes(sq[so:so + sl]).split(b"\n")[0].strip(b"\0"); L = len(s); b = ca[o:o + l].tobytes()
        if l >= 12 * L: x = np.frombuffer(b, np.float32, 3 * L).reshape(3, L)
        else:
            x = np.empty((3, L)); p = 0
            for d in range(3): x[d, 0] = struct.unpack_from("<i", b, p)[0]; x[d, 1:] = np.frombuffer(b, "<i2", L - 1, p + 4); p += 4 + 2 * (L - 1)
            x = np.cumsum(x, 1) / 1000
        nm = name.encode(); buf.append(struct.pack("<i", len(nm)) + nm + struct.pack("<i", L) + x.astype(np.float32).tobytes() + s + b"C" * L); n += 1
        if len(buf) > 2000: out.write(b"".join(buf)); buf = []
    out.write(b"".join(buf)); out.close(); return n
if __name__ == "__main__":
    want = {l.split("\t", 2)[1] for f in "AB" for l in open(f"{B}/e24/aln{f}.tsv")}; want = {t for t in want if t.startswith("AF-")}; C, S = ix(D + "_ca.index"), ix(D + ".index"); keys = C[:, 0]; R = []; seen = set()
    for l in open(D + ".lookup"):
        k, n, _ = l.split("\t", 2)
        if n in want and n not in seen:
            j = np.searchsorted(keys, int(k))
            if j < len(keys) and keys[j] == int(k): seen.add(n); j2 = np.searchsorted(S[:, 0], int(k)); R.append((n, int(C[j, 1]), int(C[j, 2]), int(S[j2, 1]), int(S[j2, 2])))
    print("targets", len(want), "found", len(R), flush=True)
    with mp.get_context("fork").Pool(NP) as p: n = sum(p.map(part, range(NP)))
    with open(O + "/exact.coords.bin", "wb") as f:
        f.write(struct.pack("<i", n))
        for i in range(NP):
            with open(f"{O}/p{i}.bin", "rb") as g:
                while (b := g.read(1 << 26)): f.write(b)
    print("written", n)
