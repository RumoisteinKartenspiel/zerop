"""Step 3/4: real closed-loop codecs with a measured rate, then the search evaluation.

Two-fold cross coding: the entropy model is trained on half A (even entry index) and used to code
half B (odd), and vice versa, so every entry's rate is out-of-sample. The decoded coordinates of all
11,211 entries then go through evallib.run_point (descriptors + Stage-1 recomputed, CA for rescoring).

usage: s3_codec.py CONFIG [CONFIG ...]   with CONFIG like  sph:0.5:0.2:b8  (quantizer:param:kappa[:bBEAM])
       lambda = kappa * delta^2 (RDO weight in A^2 per bit).  vq:256:0.0 for a k-means codebook,
       vqfix:256 for fixed-rate VQ (log2 K bits/res, no entropy coding).
       optional suffixes  :bN (beam width, default 1 = greedy RDO) :o1 (order-1 context)
       :aa (amino-acid class context)  :eN (ECVQ re-estimation passes)  :muX (bond-error weight)  :noeval
"""
import evallib as E  # first: sets 1-thread BLAS env before numpy loads
import json, os, sys, time
import numpy as np
import codec as C
import codec2 as C2

s = E.S(); N = len(s.names)
segs = [s.seg[s.off[i]:s.off[i + 1]] for i in range(N)]
PK = C.pack(s.ca, segs, s.seq)
HALF = [np.arange(0, N, 2), np.arange(1, N, 2)]


def kmeans_codebook(packed, K, seed=0, nmax=300000):
    """k-means on open-loop local-frame next-atom vectors (true frames) of the training half."""
    from sklearn.cluster import MiniBatchKMeans
    P, SG, _, L, _, _ = packed
    xs = []
    for k in range(len(L)):
        p = P[k, :L[k]]; sg = SG[k, :L[k]]
        if len(p) < 4:
            continue
        ok = (sg[3:] == sg[2:-1]) & (sg[2:-1] == sg[1:-2]) & (sg[1:-2] == sg[:-3])
        R = C.frames(p[:-3], p[1:-2], p[2:-1])
        x = np.einsum("nji,nj->ni", R, p[3:] - p[2:-1])
        xs.append(x[ok])
    X = np.concatenate(xs); rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(nmax, len(X)), replace=False)]
    km = MiniBatchKMeans(K, random_state=seed, batch_size=4096, n_init=3, max_iter=200).fit(X)
    return km.cluster_centers_


def make_q(kind, par, packed_tr):
    if kind == "sph":
        return C.SphQ(float(par))
    if kind in ("vq", "vqfix"):
        q = C.VQ(kmeans_codebook(packed_tr, int(par)))
        q.delta = float(np.sqrt(4 * np.pi * C.R0 ** 2 / q.ncell))   # used as the break-jump grid step
        return q
    raise ValueError(kind)


def code_all(cfg):
    parts = cfg.split(":"); kind, par = parts[0], parts[1]
    kappa = float(parts[2]) if len(parts) > 2 and parts[2] not in ("o1", "aa", "noeval") else 0.0
    order = 1 if "o1" in parts else 2; aa = "aa" in parts
    B = ([int(p[1:]) for p in parts if p.startswith("b") and p[1:].isdigit()] or [1])[0]
    ecvq = ([int(p[1:]) for p in parts if p.startswith("e") and p[1:].isdigit()] or [0])[0]
    mu = ([float(p[2:]) for p in parts if p.startswith("mu")] or [0.0])[0]
    D_world = [None] * N; tot = {}; nres = 0; info = {"cfg": cfg}
    t0 = time.time()
    for h in (0, 1):
        tr, te = HALF[1 - h], HALF[h]
        ptr, pte = C.subset(PK, tr), C.subset(PK, te)
        Q = make_q(kind, par, ptr)
        delta = getattr(Q, "delta", None)
        if delta is None:   # VQ: effective cell size from codebook density
            delta = float(np.sqrt(4 * np.pi * C.R0 ** 2 / Q.ncell))
        lam = kappa * delta ** 2
        if kind == "vqfix":
            m = C.Model(Q.ncell, Q.nr, 1, False).uniform()
        elif kind == "vq":
            m = C.train(ptr, Q, lam, order=order, aa=aa, density=False, beta=(20.0, 20.0))
        else:
            m, _ = C2.train2(ptr, Q, lam, order=order, aa=aa, use_pred=False, ecvq=ecvq)
        e = C2.encode2(pte, Q, m, lam, B, mu=mu)
        sm = C.summarize(pte, e)
        for k, v in e["bits"].items():
            tot[k] = tot.get(k, 0.0) + float(v.sum())
        nres += int(pte[3].sum())
        dw = C.decoded_world(pte, e)
        for j, k in enumerate(te):
            D_world[k] = dw[j]
        info[f"half{h}"] = sm; info["ncell"] = Q.ncell; info["lambda"] = lam
        info["model_table_bytes"] = m.table_bytes()
    info["bpr"] = sum(tot.values()) / nres
    for k, v in tot.items():
        info["bpr_" + k] = v / nres
    d2 = np.concatenate([((np.asarray(a) - b) ** 2).sum(1) for a, b in zip(D_world, s.ca)])
    info["rmsd"] = float(np.sqrt(d2.mean())); info["maxdev"] = float(np.sqrt(d2.max()))
    info["bond_err_rms"] = float(np.sqrt(np.mean([info[f"half{h}"]["bond_err_rms"] ** 2 for h in (0, 1)])))
    info["code_sec"] = time.time() - t0
    return D_world, info


if __name__ == "__main__":
    for cfg in sys.argv[1:]:
        tag = "c_" + cfg.replace(":", "_")
        if (E.RES / f"{tag}.json").exists():
            print(E.fmt(json.loads((E.RES / f"{tag}.json").read_text()))); continue
        dec = E.EXP / "decoded" / f"{tag}.npz"; dec.parent.mkdir(exist_ok=True)
        if dec.exists():
            z = np.load(dec, allow_pickle=True); D = list(z["D"]); info = json.loads(str(z["info"]))
        else:
            D, info = code_all(cfg)
            np.savez(dec, D=np.array(D, dtype=object), info=json.dumps(info))
        print(cfg, "bpr %.3f rmsd %.3f maxdev %.2f" % (info["bpr"], info["rmsd"], info["maxdev"]),
              {k: round(v, 3) for k, v in info.items() if k.startswith("bpr_")}, flush=True)
        (E.RES / f"code_{tag}.json").write_text(json.dumps(info, indent=1))
        if "noeval" not in cfg and not os.environ.get("COORDS_SKIP_EVAL"):
            E.run_point(tag, D, rate_bpr=info["bpr"], extra_info={"codec": info})
