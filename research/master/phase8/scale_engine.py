"""Phase 8 at scale: timed engine search of the 300 phase-1c TEST queries against a 0.5 M-entry AFDB database (same
nested subset as phase 1), our Stage 1 (t0 + 0.5 z3 - 0.5 r_t) vs 0p's (t0), K = 1000, gate 35, tm-fast1 (ours),
stock flags (0p). Steps (rerunnable): expand the AFDB subset from the compact store; 3Di vectors; r_t (CSLS, mean of
the 5 largest similarities to a 20,000-entry reference sample, as in phase 1); query vectors; engine runs.
usage: scale_engine.py SIZE  (needs GPU: queue job)"""
import sys, os, json, subprocess, time, numpy as np
size = int(sys.argv[1])
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; T = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"
S = f"/dev/shm/zerop_master/p8s_{size}"; O = f"{W}/phase8/scale_engine"; os.makedirs(S, exist_ok=True); os.makedirs(O, exist_ok=True)
env = dict(os.environ, ZC_NULL_TABLE=T + "/null_moments.f64", OMP_NUM_THREADS="16", TMPDIR="/dev/shm/zerop_master/tmp")
sys.path.insert(0, W + "/phase1"); import vecs as V
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
def splitmix(x):
    x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
with np.errstate(over="ignore"):
    sel = np.sort(np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))[:size])
if not os.path.exists(f"{S}/afdb.meta"):
    np.savetxt(f"{S}/ids.txt", sel, fmt="%d"); t = time.time()
    subprocess.run([f"{W}/bin_fe/zerop_compact_v1", "expand", D + "/zc/afdb", T + "/tier0_proj.f32", f"{S}/ids.txt", f"{S}/afdb", "--gpu"], env=env, check=True)
    json.dump({"expand_s": time.time() - t}, open(f"{O}/expand_{size}.json", "w"))
w = 0.5
if not os.path.exists(f"{S}/x.t.f16"):
    z = V.l2(np.load(D + "/vec/afdb.z3i8.npy", mmap_mode="r")[sel].astype(np.float32))
    (w * z).astype(np.float16).tofile(f"{S}/x.t.f16")
    t0 = V.l2(np.fromfile(f"{S}/afdb.tier0_fp16", np.float16).reshape(len(sel), 512).astype(np.float32))
    X = np.hstack([t0, np.sqrt(w) * z]).astype(np.float16)
    import cupy as cp
    Xg = cp.asarray(X); R = Xg[cp.asarray(np.random.default_rng(0).choice(len(sel), 20000, replace=False))]; rt = cp.zeros(len(sel), cp.float32)
    for c0 in range(0, len(sel), 4096):
        Sm = (Xg[c0:c0 + 4096] @ R.T).astype(cp.float32)
        rt[c0:c0 + 4096] = cp.sort(cp.partition(Sm, Sm.shape[1] - 6, axis=1)[:, -6:], axis=1)[:, :-1].mean(1)
    cp.asnumpy(rt).tofile(f"{S}/rt.f32"); del Xg
# queries: the 300 phase-1c TEST queries (expanded SCOPe DB of contam.py, order = sorted SCOPe store ids)
Q = "/dev/shm/zerop_master/p1c/dump.t0@500000_q"
if not os.path.exists(f"{S}/x.q.f16"):
    look = [l.split("\t")[1].replace(".pdb", "") for l in open("/dev/shm/zerop_master/fs_scope/db.lookup")]
    ids = [int(x) for x in open("/dev/shm/zerop_master/p1c/dump.t0@500000_q_ids.txt").read().split()]
    qn = [look[i] for i in ids]
    zq = V.Z3Model.load(W + "/phase1/z3model_dev.npz").transform(V.scope_3di(qn)).astype(np.float16); zq.tofile(f"{S}/x.q.f16")
    open(f"{S}/q.names", "w").write("".join(n + "\n" for n in qn))
if os.environ.get("SE_BUILD_ONLY"): sys.exit(0)   # inputs only (borrowed-GPU lanes); timings stay on GPU 6
STOCK = ["--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1", "--csls", "0", "--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"]
runs = {"0p_t0_k1000": [f"{W}/bin_fe/zerop_fe_gpu_v5"] + STOCK,
        "ours_k1000": [f"{W}/bin_fe/zerop_fe_gpu_v5"] + STOCK + ["--tm-fast1", "--gate-thresh", "35", "--s1-extra", f"{S}/x.t.f16", f"{S}/x.q.f16", "--s1-bias", f"{S}/rt.f32", "--s1-bias-w", "0.5"]}
for rep in (1, 2, 3):
    for tag, cmd in runs.items():
        rec = f"{O}/{tag}_{size}_r{rep}.json"
        if os.path.exists(rec): continue
        hits = f"{S}/{tag}.tsv"; tj = f"{O}/{tag}_{size}_r{rep}.timing.json"
        c = [cmd[0], "search", Q, f"{S}/afdb", hits, "--topk", "1000", "--max-out", "1000", "--timing-json", tj, "--no-exclude-self"] + cmd[1:]
        t = time.time(); r = subprocess.run(c, env=dict(os.environ), capture_output=True, text=True); wall = time.time() - t
        json.dump({"tag": tag, "size": size, "rep": rep, "wall_s": wall, "n_queries": 300, "ms_per_query": 1000 * wall / 300,
                   "rc": r.returncode, "stderr_tail": r.stderr[-1500:], "cmd": " ".join(c)}, open(rec, "w"), indent=1)
        print(tag, rep, f"{wall:.2f} s", r.returncode, flush=True)
