"""Decode speed of the closed-loop codec (reconstruction side only, 1 thread).

Per residue the decoder: symbol -> (alpha, phi, r) by table lookup, local frame from the 3 previous decoded atoms,
D[i] = c + R x_hat. Entropy-decoding the symbol (range/ANS step) is not included (about 10-20 ns in C++).
(1) batched numpy over all entries (as in a bulk decode), (2) one entry at a time (as for a shortlisted
candidate at search time). Checks that the reconstruction equals the stored decoded coordinates.
"""
import evallib as E
import time, json
import numpy as np
import codec as C

z = np.load(E.EXP / "decoded" / "c_sph_0.3_0.2_b8_e3.npz", allow_pickle=True)
s = E.S(); N = len(s.names)
print("loaded", flush=True)
DZ = z["D"]  # load the object array once
segs = [s.seg[s.off[i]:s.off[i + 1]] for i in range(N)]
# decoded coords back to the canonical frame and the symbol-equivalent local vectors
can = []
for k in range(N):
    _, R, t = C.canonicalize(s.ca[k]); can.append((np.asarray(DZ[k]) - t) @ R.T)
L = np.array([len(c) for c in can]); Lm = L.max(); print("canon done", flush=True)
D0 = np.zeros((N, Lm, 3))
for k in range(N):
    D0[k, :L[k]] = can[k]
X = np.zeros((N, Lm, 3))
for i in range(3, Lm):
    a = np.nonzero(L > i)[0]
    R = C.frames(D0[a, i - 3], D0[a, i - 2], D0[a, i - 1])
    X[a, i] = np.einsum("nji,nj->ni", R, D0[a, i] - D0[a, i - 1])
print("X done", flush=True)
# (1) batched decode
t = time.perf_counter(); D = np.zeros_like(D0); D[:, :3] = D0[:, :3]
for i in range(3, Lm):
    a = np.nonzero(L > i)[0]
    R = C.frames(D[a, i - 3], D[a, i - 2], D[a, i - 1])
    D[a, i] = D[a, i - 1] + np.einsum("nij,nj->ni", R, X[a, i])
tb = time.perf_counter() - t
err = max(np.abs(D[k, :L[k]] - D0[k, :L[k]]).max() for k in range(N))
# (2) per-entry scalar loop (pure Python/numpy small ops) on 300 entries
idx = np.arange(0, N, N // 300)[:300]; nres = 0
t = time.perf_counter()
for k in idx:
    d = np.zeros((L[k], 3)); d[:3] = D0[k, :3]; x = X[k]
    for i in range(3, L[k]):
        a, b, c = d[i - 3], d[i - 2], d[i - 1]
        e1 = c - b; e1 /= np.sqrt(e1 @ e1)
        n = np.cross(b - a, e1); n /= np.sqrt(n @ n); m = np.cross(n, e1)
        d[i] = c + x[i, 0] * e1 + x[i, 1] * m + x[i, 2] * n
    nres += L[k]
ts = time.perf_counter() - t
out = {"batched_res_per_s": float(L.sum() / tb), "per_entry_python_res_per_s": float(nres / ts),
       "max_abs_recon_err_A": float(err)}
print(json.dumps(out))
(E.RES / "decode_speed.json").write_text(json.dumps(out, indent=1))
