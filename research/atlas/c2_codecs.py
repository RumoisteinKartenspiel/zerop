"""E3 of the referee plan: simple codecs for C-alpha traces at the error of ours. 20,000 random structures of the atlas set, original coordinates (exact.xyz of c1_fulllen.py).
grid+delta: coordinates rounded to a cubic grid, differences along the chain; (a) order-0 entropy of the difference triple (what an ideal entropy coder without context needs), (b) xz -9, (c) zstd -19 on the bytes, all entries in one stream.
ours: research codec, error measured here on the same entries; its bytes are the file sizes of the whole store divided by its residues (paper, Extended Data Table 4b). usage: c2_codecs.py"""
import lzma, numpy as np, zstandard
def rms(x, y):   # after superposition: the codec stores every trace in its own frame
    x = x - x.mean(0); y = y - y.mean(0); U, S, V = np.linalg.svd(x.T @ y); return np.sqrt((((x @ (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V)) - y) ** 2).sum(1).mean())
M = "/dev/shm/zerop_master/atlas"; off = np.fromfile(M + "/ca.off", "<u8").astype(np.int64); X = np.memmap(M + "/c1/exact.xyz", "<f4", "r"); C = np.memmap(M + "/ca.xyz", "<f4", "r"); rng = np.random.default_rng(5); S = []; D = []
for k in rng.permutation(len(off) - 1):
    a, b = int(off[k]), int(off[k + 1]); x = np.array(X[3 * a:3 * b]).reshape(3, -1)
    if b - a < 20 or not x.any(): continue   # not a structure of c1
    S.append(x.T.astype(float)); D.append(rms(x.T.astype(float), np.array(C[3 * a:3 * b], float).reshape(3, -1).T) ** 2)
    if len(S) == 20000: break
N = sum(map(len, S)); print("entries", len(S), "residues", N, "| ours: r.m.s. error %.3f A at 0.727 B/residue" % np.sqrt(np.average(D, weights=[len(s) for s in S])))
def H(a): c = np.unique(a, return_counts=True)[1]; p = c / c.sum(); return -(p * np.log2(p)).sum() / 8
for st in (.2, .3, .45, .6, 1.0, 1.5, 2.0):
    Z = [np.round(x / st).astype(int) for x in S]; err = np.sqrt(sum(((z * st - x) ** 2).sum() for z, x in zip(Z, S)) / N); d = np.concatenate([np.diff(z, axis=0) for z in Z]); d = np.clip(d, -127, 127)
    b = d.T.astype(np.int8).tobytes(); print("grid+delta, step %.2f A: error %.3f A; entropy of triples %.3f, xz %.3f, zstd-19 %.3f B/residue" % (st, err, H((d[:, 0] + 128) * 65536 + (d[:, 1] + 128) * 256 + d[:, 2] + 128), len(lzma.compress(b, preset=9)) / N, len(zstandard.ZstdCompressor(level=19).compress(b)) / N), flush=True)
