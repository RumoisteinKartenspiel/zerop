"""Writes the 7.5 M structures of the development benchmark (Foldseek database m_all: AFDB cluster representatives and others + SCOPe40) in the 256 learned letters, entries in key order.
Coordinates get noise of 0.13 A per axis, the error of the coarse trace. usage: l8_encode.py CODE.pt cent | l8_encode.py CODE.pt PART NPART   -> CODE.cent.npy; /dev/shm/zerop_master/dev/big/NAME.PART.u8 (+ db.off, db.len once)"""
import sys, os, time, numpy as np
AV = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, torch.nn.functional as F, l2_train as T
F_ = "/home/noahh/frontier_testbed/ram_backup/zerop_master/fs_scale/m_all"; B = "/dev/shm/zerop_master/dev/big/"; os.makedirs(B, exist_ok=True)
lut = np.full(256, 20, np.uint8)
for s in (b"ACDEFGHIKLMNPQRSTVWY", b"acdefghiklmnpqrstvwy"): lut[np.frombuffer(s, np.uint8)] = np.arange(20)
def index(e):
    i = np.loadtxt(F_ + e + ".index", dtype=np.int64) if not os.path.exists(B + f"ix{e}.npy") else np.load(B + f"ix{e}.npy")
    if not os.path.exists(B + f"ix{e}.npy"): i = i[np.argsort(i[:, 0], kind="stable")]; np.save(B + f"ix{e}.tmp{os.getpid()}.npy", i); os.replace(B + f"ix{e}.tmp{os.getpid()}.npy", B + f"ix{e}.npy")
    return i
def coords(b, L):   # Foldseek Coordinate16: per axis int32 start and int16 differences, in 1/1000 A; raw floats when a difference does not fit
    if len(b) >= 12 * L and len(b) - 12 * L <= 2: return np.frombuffer(b, "<f4", 3 * L).reshape(3, L).T
    X = np.empty((L, 3), np.float32); p = 0
    for a in range(3): v = np.empty(L, np.int64); v[0] = int.from_bytes(b[p:p + 4], "little", signed=True); v[1:] = np.frombuffer(b, "<i2", L - 1, p + 4); X[:, a] = np.cumsum(v) / 1000.; p += 4 + 2 * (L - 1)
    return X
def net_(): ck = torch.load(AV[0]); n = T.Code(**ck["cfg"]).cuda().eval(); n.load_state_dict(ck["w"]); return n
def encode(net, X, A, S, off, C, noise=.13):   # letters (C given) or embeddings
    L = np.diff(off); o = np.argsort(L, kind="stable"); X, A, S = (torch.from_numpy(z).cuda() for z in (X, A, S)); O = torch.from_numpy(off).cuda(); X = X + noise * torch.randn_like(X) if noise else X
    R = torch.zeros(len(A), dtype=torch.uint8, device="cuda") if C is not None else torch.zeros(len(A), net.cfg["dim"], dtype=torch.float16, device="cuda"); i = 0
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        while i < len(o):
            b = max(1, min(512, int(8e6 // max(64, L[o[min(len(o) - 1, i + 511)]]) ** 2))); k = torch.from_numpy(o[i:i + b].copy()).cuda(); i += b; l = O[k + 1] - O[k]; N = int(l.max()); j = torch.arange(N, device="cuda")[None]; m = j < l[:, None]; w = (O[k][:, None] + j).clamp(max=len(A) - 1)
            x = X[w] * m[..., None]; x = x - (x.sum(1) / l[:, None])[:, None]; x = x * m[..., None]; e, _ = net(x, torch.where(m, A[w].long(), 21), torch.where(m, S[w].long(), 21), l); e = e[m]; R[w[m]] = (e.float() @ C.T).argmax(1).to(torch.uint8) if C is not None else e.half()
    return R
if __name__ == "__main__":
    net = net_(); cf = AV[0].replace(".pt", ".cent.npy"); nm = os.path.basename(AV[0])[:-3]; t0 = time.time()
    if AV[1] == "cent":
        E = []
        for f, n in (("scope.npz", 11000), ("afdb.npz", 30000)): Z = T.load(f); n = min(n, len(Z["off"]) - 1); e = int(Z["off"][n]); E.append(encode(net, Z["xyz"][:e].astype(np.float32), Z["aa"][:e], Z["ss"][:e], Z["off"][:n + 1].astype(np.int64), None))
        E = torch.cat(E); torch.manual_seed(0); X = E[torch.randint(len(E), (600000,), device="cuda")].float(); C = X[:256].clone()
        for _ in range(40): a = (X @ C.T).argmax(1); C = F.normalize(torch.zeros_like(C).index_add_(0, a, X) + 1e-6 * C, dim=1)
        np.save(cf, C.cpu().numpy()); print("centroids", C.shape, "mean cosine %.3f" % (X @ C.T).max(1).values.mean(), "%.0f s" % (time.time() - t0)); sys.exit()
    part, np_ = int(AV[1]), int(AV[2]); C = torch.from_numpy(np.load(cf)).cuda(); I, J, K = index(""), index("_ss"), index("_ca"); assert (I[:, 0] == J[:, 0]).all() and (I[:, 0] == K[:, 0]).all(); L = I[:, 2] - 2; assert (J[:, 2] - 2 == L).all()
    off = np.r_[0, np.cumsum(L)]; n = len(L)
    if part == 0: off.astype("<u8").tofile(B + "db.off"); np.save(B + "db.keys.npy", I[:, 0])
    cut = np.searchsorted(off, np.linspace(0, off[-1], np_ + 1)); a, z = int(cut[part]) if part else 0, int(cut[part + 1]) if part + 1 < np_ else n; f = [np.memmap(F_ + e, np.uint8, "r") for e in ("", "_ss", "_ca")]; out = open(B + f"{nm}.{part}.u8.tmp", "wb"); bad = 0
    from concurrent.futures import ThreadPoolExecutor
    def read(r):   # one block of entries, files read in one piece when the entries are neighbours
        s, e = r; X = np.empty((off[e] - off[s], 3), np.float32); A = np.empty(len(X), np.uint8); S = A.copy()
        for k in range(s, e): u, v = off[k] - off[s], off[k + 1] - off[s]; l = v - u; A[u:v] = lut[f[0][I[k, 1]:I[k, 1] + l]]; S[u:v] = lut[f[1][J[k, 1]:J[k, 1] + l]]; X[u:v] = coords(f[2][K[k, 1]:K[k, 1] + K[k, 2]].tobytes(), l)
        return s, e, X, A, S
    import multiprocessing as mp; blocks = [(s, min(z, s + 20000)) for s in range(a, z, 20000)]
    with mp.get_context("fork").Pool(6) as P:
        for s, e, X, A, S in P.imap(read, blocks): out.write(encode(net, X, A, S, off[s:e + 1] - off[s], C).cpu().numpy().tobytes()); print(f"{e - a} of {z - a} {time.time() - t0:.0f} s", flush=True) if (s - a) // 20000 % 20 == 0 else None
    out.close(); assert os.path.getsize(B + f"{nm}.{part}.u8.tmp") == off[z] - off[a]; os.replace(B + f"{nm}.{part}.u8.tmp", B + f"{nm}.{part}.u8"); print("part done", part, z - a, "entries %.0f s" % (time.time() - t0))
