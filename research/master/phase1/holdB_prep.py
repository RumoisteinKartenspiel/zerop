"""Hold-out B (protocol: the union budget and the number of entries sent to 3D were chosen on the 300 phase-1c TEST
queries = set A). Set B = 300 further TEST queries, disjoint from A (scale_recall.py --dump-seed 5 --dump-exclude A).
This script: the engine query DB of B (expand of the SCOPe store, as contam.py) and the Foldseek key list of B.
usage: holdB_prep.py DUMP_TAG OUTDIR"""
import sys, os, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vecs as V
tag, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
W = "/home/noahh/frontier_testbed/zerop_master"; T = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"
names = V.scope_names(); qsel = np.load(f"{W}/phase1/contam/{tag}.npz")["qsel"]
A = set(np.load(f"{W}/phase1/contam/dump.t0@500000.npz")["qsel"].tolist()); assert not (set(qsel.tolist()) & A) and len(qsel) == 300
look = [l.split("\t")[1].replace(".pdb", "") for l in open("/dev/shm/zerop_master/fs_scope/db.lookup")]; lpos = {n: i for i, n in enumerate(look)}
qn = [names[q] for q in qsel]
np.savetxt(f"{out}/queries.keys", sorted(lpos[n] for n in qn), fmt="%d"); open(f"{out}/queries.names", "w").write("".join(n + "\n" for n in qn))
if not os.path.exists(f"{out}/qB.meta"):
    env = dict(os.environ, ZC_NULL_TABLE=T + "/null_moments.f64", OMP_NUM_THREADS="8")
    subprocess.run([f"{W}/bin_fe/zerop_compact_v1", "expand", "/dev/shm/zerop_master/zc_scope/scope", T + "/tier0_proj.f32", f"{out}/queries.keys", f"{out}/qB"], env=env, check=True)
print("ok", len(qn))
