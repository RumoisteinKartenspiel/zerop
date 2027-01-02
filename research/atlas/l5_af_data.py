"""Arrays of the proteins in the AFDB training pairs (decoded coarse traces) -> l0/af.npz; names as in the database. usage: l5_af_data.py"""
import numpy as np
O = "/dev/shm/zerop_master/dev/l0/"; M = "/dev/shm/zerop_master/atlas"; lut = np.full(256, 20, np.uint8)
for s in (b"ACDEFGHIKLMNPQRSTVWY", b"acdefghiklmnpqrstvwy"): lut[np.frombuffer(s, np.uint8)] = np.arange(20)
nm = {int(k): n for k, n, _ in (l.split("\t") for l in open(M + "/n.lookup"))}; K = np.unique(np.load(O + "af/pairs.npy")); off = np.fromfile(M + "/ca.off", "<u8").astype(np.int64); qm = np.fromfile(M + "/qmap.u32", "<u4"); pk = qm[K].astype(np.int64); L = off[pk + 1] - off[pk]; C = np.memmap(M + "/ca.xyz", "<f4", "r"); o = np.r_[0, np.cumsum(L)]; X = np.empty((o[-1], 3), np.float32); A = np.empty(o[-1], np.uint8); S = A.copy(); f = [np.memmap(M + "/n" + e, np.uint8, "r") for e in ("", "_ss")]; ix = []
for e in ("", "_ss"): i = np.fromstring(open(f"{M}/n{e}.index").read(), dtype=np.int64, sep=" ").reshape(-1, 3); i = i[np.argsort(i[:, 0])]; j = np.searchsorted(i[:, 0], K); assert (i[j, 0] == K).all(); ix.append(i[j])
assert (ix[0][:, 2] == L + 2).all() and (ix[1][:, 2] == L + 2).all()
for n in range(len(K)): a, b = o[n], o[n + 1]; X[a:b] = np.array(C[3 * off[pk[n]]:3 * off[pk[n] + 1]]).reshape(3, -1).T; A[a:b] = lut[f[0][ix[0][n, 1]:ix[0][n, 1] + L[n]]]; S[a:b] = lut[f[1][ix[1][n, 1]:ix[1][n, 1] + L[n]]]
np.savez(O + "af.npz", xyz=X, aa=A, ss=S, off=o, names=np.array([nm[k] for k in K.tolist()])); print(len(K), "proteins", o[-1], "residues")
