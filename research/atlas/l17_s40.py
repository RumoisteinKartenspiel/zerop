"""SCOPe40 alone in the letters of any code, for l16_tune.py: big/s40.CODE.u8, and once s40.ca.{xyz,off}, s40.qrows.u32, s40.all.out (every domain as candidate). usage: l17_s40.py CODE.pt"""
import sys, os, numpy as np
AV = sys.argv[1:]; D = "/dev/shm/zerop_master/dev/"; B = D + "big/"; R = sorted((int(i), n) for i, n in np.load(B + "rows.npy", allow_pickle=True)); n = len(R); QN = [l.strip() for l in open(D + "val.names")]; off = np.fromfile(B + "s40.off", "<u8").astype(np.int64)
import torch, l2_train as T; sys.argv += ["x"]; import l8_encode as E; E.AV[:] = AV
S = T.load("scope.npz"); nid = {m: i for i, m in enumerate(S["names"])}; I = np.load(B + "ix_ca.npy"); f = np.memmap(E.F_ + "_ca", np.uint8, "r"); U = np.fromfile(B + "s40.u16", "<u2")
X = np.concatenate([E.coords(f[I[r, 1]:I[r, 1] + I[r, 2]].tobytes(), int(off[k + 1] - off[k])) for k, (r, _) in enumerate(R)])
net = E.net_(); C = torch.from_numpy(np.load(AV[0].replace(".pt", ".cent.npy"))).cuda(); torch.manual_seed(0); E.encode(net, X, (U % 21).astype(np.uint8), (U // 21).astype(np.uint8), off, C).cpu().numpy().tofile(B + f"s40.{os.path.basename(AV[0])[:-3]}.u8")
if not os.path.exists(B + "s40.qrows.u32"):
    g = np.random.default_rng(0); Y = X + g.normal(0, .13, X.shape).astype(np.float32); np.concatenate([Y[off[k]:off[k + 1]].T.ravel() for k in range(n)]).astype("<f4").tofile(B + "s40.ca.xyz"); off.astype("<u8").tofile(B + "s40.ca.off"); pos = {m: k for k, (_, m) in enumerate(R)}; a = np.zeros((len(QN), n), [("i", "<u4"), ("s", "<f4")]); a["i"] = np.arange(n); a.tofile(B + "s40.all.out"); np.array([pos[q] for q in QN], "<u4").tofile(B + "s40.qrows.u32")
print("done", AV[0])
