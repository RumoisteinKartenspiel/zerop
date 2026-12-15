"""Engine inputs for a learned Stage-1 map u = f([t0, sqrt(.5) z3]) on SCOPe40 or CATH S40, using only engine features
that exist: the engine scores t0_q.t0_t + x_q.x_t (+ bias). 768-D u: tier0 := u[:512], x := u[512:]. 256-D u:
tier0 := 0, x := u. Writes a DB copy (symlinks + new tier0), x.t/x.q (fp16) and r_t (k=50, in u space).
Maps: wccn (phase1/wccn_dev_l0.1.npz, mu/M) or mlp (phase1/mlp_afdb.npz). usage: make_map_inputs.py scope|cath wccn|mlp OUTDIR"""
import sys, os, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
ds, mp, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
if ds == "scope":
    P = "/home/noahh/frontier_testbed/data/prep/db/scope40"; names = open("/home/noahh/frontier_testbed/data/prep/set.names.txt").read().split()
    ss3 = V.scope_3di(names); dbn = "scope40"
else:
    H = "/home/noahh/frontier_testbed/zerop_master/h_cath/data/"; P = H + "db/cath40"; names = open(H + "set.names.txt").read().split(); dbn = "cath40"
    look = {l.split("\t")[1]: int(l.split("\t")[0]) for l in open(H + "fsdb/cath40.lookup")}; ss = V.read_fsdb(H + "fsdb/cath40_ss"); ss3 = [ss[look[n]] for n in names]
t0 = V.l2(np.fromfile(P + ".tier0_fp16", np.float16).reshape(-1, 512).astype(np.float32)); assert len(t0) == len(names)
z3 = V.Z3Model.load("/home/noahh/frontier_testbed/zerop_master/phase1/z3model_dev.npz").transform(ss3).astype(np.float32)
X = np.hstack([t0, np.sqrt(0.5) * z3]).astype(np.float32)
m = np.load(f"/home/noahh/frontier_testbed/zerop_master/phase1/{dict(wccn='wccn_dev_l0.1', wtm='wccn_tm_l0.1').get(mp, 'mlp_afdb')}.npz")
if mp in ("wccn", "wtm"): U = V.l2((X - m["mu"]) @ m["M"])
else:
    Z = X - m["mu"]; U = V.l2((Z @ m["A"].T + np.maximum(Z @ m["W1"].T + m["b1"], 0) @ m["W2"].T).astype(np.float32))
for e in (".meta", ".feat_u8", ".rscale_f32", ".aa", ".ca"):
    if os.path.exists(P + e) and not os.path.exists(f"{out}/{dbn}{e}"): os.symlink(P + e, f"{out}/{dbn}{e}")
if U.shape[1] == 768: tz, x = U[:, :512], U[:, 512:]
else: tz, x = np.zeros((len(U), 512), np.float32), U
tz.astype(np.float16).tofile(f"{out}/{dbn}.tier0_fp16"); x.astype(np.float16).tofile(f"{out}/x.t.f16"); x.astype(np.float16).tofile(f"{out}/x.q.f16")
rt = np.zeros(len(U), np.float32)
for i in range(0, len(U), 4096):
    S = U[i:i + 4096] @ U.T; S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -np.inf; rt[i:i + 4096] = np.partition(S, -50, axis=1)[:, -50:].mean(1)
rt.tofile(f"{out}/rt_k50.f32"); print("wrote", out, U.shape, x.shape[1])
