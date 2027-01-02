"""Arrays for the alphabet: SCOPe40 (original C-alpha) and 100,000 random AFDB cluster representatives (decoded 0.45 A trace) as distractors. -> l0/{scope,afdb}.npz with xyz, aa, ss, off, names"""
import struct, numpy as np
T = "/home/noahh/frontier_testbed"; O = "/dev/shm/zerop_master/dev/l0"; M = "/dev/shm/zerop_master/atlas"; AB = b"ACDEFGHIKLMNPQRSTVWY"; lut = np.full(256, 20, np.uint8); lut[np.frombuffer(AB, np.uint8)] = np.arange(20); lut[np.frombuffer(AB.lower(), np.uint8)] = np.arange(20)
def db(p, want=None):
    ix = np.array([l.split() for l in open(p + ".index")], np.int64); ix = ix if want is None else ix[np.isin(ix[:, 0], want)]; f = np.memmap(p, np.uint8, "r"); return {int(k): lut[np.array(f[o:o + n])] for k, o, n in ix}
b = open(T + "/ram_backup/zerop_master/h_codec/db/exact/raw.coords.bin", "rb").read(); n = struct.unpack_from("i", b)[0]; p = 4; X = []; A = []; N = []
for i in range(n):
    k = struct.unpack_from("i", b, p)[0]; N.append(b[p + 4:p + 4 + k].decode()); p += 4 + k; L = struct.unpack_from("i", b, p)[0]; p += 4; X.append(np.frombuffer(b, "<f4", 3 * L, p).reshape(3, L).T); A.append(lut[np.frombuffer(b, np.uint8, L, p + 12 * L)]); p += 14 * L
F = T + "/ram_backup/zerop_master/fs_scope/db"; key = {l.split("\t")[1].replace(".pdb", ""): int(l.split("\t")[0]) for l in open(F + ".lookup")}; ss = db(F + "_ss"); keep = [i for i in range(n) if N[i] in key and len(ss[key[N[i]]]) >= len(X[i])]; S = [ss[key[N[i]]][:len(X[i])] for i in keep]
X = [X[i] for i in keep]; A = [A[i] for i in keep]; N = [N[i] for i in keep]; np.savez(O + "/scope.npz", xyz=np.concatenate(X), aa=np.concatenate(A), ss=np.concatenate(S), off=np.cumsum([0] + [len(x) for x in X]), names=np.array(N)); print("scope", len(N), "of", n, "length differs", sum(len(ss[key[m]]) - 2 != len(x) for m, x in zip(N, X)))
off = np.fromfile(M + "/ca.off", "<u8").astype(np.int64); C = np.memmap(M + "/ca.xyz", "<f4", "r"); K = np.sort(np.random.default_rng(3).permutation(len(off) - 1)[:100000]); qm = np.fromfile(M + "/qmap.u32", "<u4"); ok = np.flatnonzero(qm != 0xffffffff); p2n = np.zeros(len(off), np.int64); p2n[qm[ok]] = ok; aa = db(M + "/n", p2n[K]); ss = db(M + "/n_ss", p2n[K]); X = []; A = []; S = []; kk = []
for k in K.tolist():
    L = int(off[k + 1] - off[k]); a, s = aa[int(p2n[k])], ss[int(p2n[k])]
    if len(a) != L + 2 or len(s) < L or L < 20: continue
    X.append(np.array(C[3 * off[k]:3 * off[k + 1]]).reshape(3, L).T); A.append(a[:L]); S.append(s[:L]); kk.append(k)
np.savez(O + "/afdb.npz", xyz=np.concatenate(X), aa=np.concatenate(A), ss=np.concatenate(S), off=np.cumsum([0] + [len(x) for x in X]), names=np.array(kk)); print("afdb", len(kk), "residues", sum(map(len, X)), "unknown aa share", np.mean(np.concatenate(A) == 20), "ss", np.mean(np.concatenate(S) == 20))
