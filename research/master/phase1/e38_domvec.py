"""E38: whole-chain vectors against domain-level vectors in the vector shortlist, 7.5 M AFDB entries + SCOPe40, 300 set-A queries.
Score of a chain = max over its vectors x of q.x - 0.5 r(x); x = [t0, sqrt(0.5) z3], r(x) = mean of the 5 largest similarities to one fixed sample of 20,000 whole-chain vectors ("sum0.5+csls").
Modes: chain (whole-chain vector only), domains (whole chain + structural domains, phase3/dom/domcut), equal (control: whole chain + the same number of pieces of equal length).
Runs in chunks of rows; pieces, features and vectors of a chunk are deleted. usage: e38_domvec.py WORKDIR OUTDIR [MAXCHUNKS]"""
import sys, os, json, subprocess, time, numpy as np, cupy as cp
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
G, O = sys.argv[1:3]; MAXC = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9; os.makedirs(G, exist_ok=True); W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; T = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"
A, B, CMIN, CH, K = 0.262, -1.223, 5.0, 500000, 50000; M = V.Z3Model.load(W + "/phase1/z3model_dev.npz")
def z3(s): return M.transform(s, int8=True)
if __name__ == "__main__":
    pool = Pool(24); names = V.scope_names(); NS = len(names); keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); NA = len(keys); t0a = np.memmap(D + "/vec/afdb.t0f16", np.float16, "r").reshape(NA, 512); z3a = np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")
    s5 = np.float32(np.sqrt(.5)); mk = lambda t, z: np.hstack([V.l2(np.asarray(t, np.float32)), s5 * V.l2(np.asarray(z, np.float32))]).astype(np.float32); S = np.hstack([V.scope_tier0(names).astype(np.float32), s5 * np.load("/dev/shm/zerop_master/p1/z3_scope.npy").astype(np.float32)])
    qs = np.load(W + "/phase1/contam/dump.t0@500000.npz")["qsel"]; nq = len(qs); Q = cp.asarray(S[qs]); rs = np.sort(np.random.default_rng(0).choice(NS + NA, 20000, replace=False)); R = cp.asarray(np.vstack([S[rs[rs < NS]], mk(t0a[rs[rs >= NS] - NS], z3a[rs[rs >= NS] - NS])])).T
    def score(X):
        out = np.empty((nq, len(X)), np.float32)
        for i in range(0, len(X), 16384):
            x = cp.asarray(X[i:i + 16384]); s = x @ R; r = cp.sort(cp.partition(s, s.shape[1] - 6, axis=1)[:, -6:], axis=1); r = r[:, :-1].mean(1); out[:, i:i + 16384] = cp.asnumpy(Q @ x.T - .5 * r[None])   # the best one is always dropped, as in scale_recall.csls_bias
        return out
    modes = ("chain", "domains", "equal"); P = {m: np.full((nq, NS + NA), -9, np.float32) for m in modes}; b = score(S); b[np.arange(nq), qs] = -9
    for m in modes: P[m][:, :NS] = b
    st = {m: {"cut": 0, "trimmed": 0, "pieces": 0} for m in modes[1:]}; env = dict(os.environ, ZC_NULL_TABLE=T + "/null_moments.f64", OMP_NUM_THREADS="24", OPENBLAS_NUM_THREADS="1"); done = 0; t00 = time.time(); thr = f"{A}"
    for a in range(0, NA, CH):
        if a // CH >= MAXC: break
        e = min(NA, a + CH); g = score(mk(t0a[a:e], z3a[a:e])); np.arange(a, e, dtype=np.uint32).tofile(G + "/rows.u32")
        for m in modes: P[m][:, NS + a:NS + e] = g
        for m in modes[1:]:
            t = time.time(); r = json.loads(subprocess.run([W + "/phase3/dom/domcut", "cut", D + "/fsdb/afdb50", G + "/rows.u32", thr, str(CMIN), G + "/p"] + (["--equal"] if m == "equal" else []), capture_output=True, text=True, check=True, env=env).stdout); assert r["bad"] == 0, r; t1 = time.time()
            for k in st[m]: st[m][k] += r[k]
            own = np.fromfile(G + "/p.owner.u32", np.uint32).astype(np.int64); q = subprocess.run([W + "/bin_fe/zerop_compact_v1", "build", G + "/p.coords.bin", T + "/tier0_proj.f32", G + "/z", "--level", "1", "--vec-out", G + "/v.f16", "--gpu"], capture_output=True, text=True, env=env)
            assert q.returncode == 0, q.stderr[-2000:]; tv = np.fromfile(G + "/v.f16", np.float16).reshape(-1, 512); assert len(tv) == len(own), (len(tv), len(own)); t2 = time.time()
            L = open(G + "/p.3di").read().split("\n")[:-1]; zv = np.concatenate(pool.map(z3, [L[i:i + 8000] for i in range(0, len(L), 8000)])); s = score(mk(tv, zv)); y = P[m][:, NS:]
            for i in range(nq): np.maximum.at(y[i], own, s[i])
            print(a // CH, m, r, "cut %.0f s, features %.0f s, rest %.0f s" % (t1 - t, t2 - t1, time.time() - t2), "bad vectors", int((~np.isfinite(tv)).any(1).sum()), flush=True)
            for f in os.listdir(G):
                if f[:2] in ("p.", "z.", "v."): os.remove(G + "/" + f)
        done = e
    for m in modes:
        top = np.empty((nq, K), np.int64)
        for i in range(nq): o = np.argpartition(-P[m][i], K)[:K]; top[i] = o[np.argsort(-P[m][i][o])]
        top = np.where(top >= NS, top - NS, -1 - top); np.savez(O + f"/dump_{m}.npz", top=top, qsel=qs)   # AFDB row, SCOPe entries negative
    json.dump({"definition": __doc__, "rows": done, "pieces": st, "wall_s": time.time() - t00}, open(O + "/run.json", "w"), indent=1)
