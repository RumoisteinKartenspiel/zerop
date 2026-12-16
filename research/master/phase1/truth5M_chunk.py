"""5 M structure truth, chunked (coordinator 22:40 item 4: a 5 M structure truth; the expanded 5 M DB (~100 GB) fits
neither the RAM disk nor the work directory). The nested 5 M set = splitmix64 ranks 0..5M (seed 20261215); ranks 0..0.5M
are the 0.5 M set (dense_truth50k.tsv exists). Chunk c (1..9) = ranks c*0.5M..(c+1)*0.5M, expanded to disk scratch,
exhaustive 0p (int8 SW on every entry; top 50,000 per query by final score kept, 3D-rescored), rows with TM >= 0.4 kept,
expansion deleted. usage: truth5M_chunk.py C"""
import sys, os, subprocess, json, time, shutil, numpy as np
c = int(sys.argv[1]); assert 1 <= c <= 14   # 10-14: ranks 5 M .. all (7.5 M truth), chunk 14 takes the remainder
W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"; T = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"
O = f"{W}/phase1/truth5M"; os.makedirs(O, exist_ok=True); out = f"{O}/chunk{c}.tm04.tsv"
if os.path.exists(out): sys.exit(0)
keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
def splitmix(x):
    x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
with np.errstate(over="ignore"):
    order = np.argsort(splitmix(keys.astype(np.uint64) ^ np.uint64(20261215)))
sel = np.sort(order[c * 500000:(c + 1) * 500000 if c < 14 else len(order)])
while int(subprocess.run(["du", "-s", "--block-size=1G", W], capture_output=True, text=True).stdout.split()[0]) > 100: time.sleep(60)   # work dir <= 130 GB
S = f"{W}/scratch/t5M_c{c}"; shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
env = dict(os.environ, ZC_NULL_TABLE=T + "/null_moments.f64", OMP_NUM_THREADS="8", TMPDIR="/dev/shm/zerop_master/tmp")
np.savetxt(f"{S}/ids.txt", sel, fmt="%d"); t = time.time()
subprocess.run([f"{W}/bin_fe/zerop_compact_v1", "expand", D + "/zc/afdb", T + "/tier0_proj.f32", f"{S}/ids.txt", f"{S}/afdb", "--gpu"], env=env, check=True)
te = time.time() - t
subprocess.run([f"{W}/bin_fe/zerop_fe_gpu_v5", "search", "/dev/shm/zerop_master/p1c/dump.t0@500000_q", f"{S}/afdb", f"{S}/dense.tsv", "--dense", "--max-out", "50000",
                "--no-exclude-self", "--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1", "--csls", "0", "--aa-weight", "1.4", "--rev",
                "--comp-bias", "--rescore3d", "--tm-fast1", "--timing-json", f"{O}/chunk{c}.timing.json"], env=env, check=True, stdout=open(f"{O}/chunk{c}.log", "w"), stderr=subprocess.STDOUT)
n = k = 0
with open(f"{S}/dense.tsv") as f, open(out + ".tmp", "w") as g:
    for l in f:
        n += 1
        if float(l.split("\t")[4]) >= 0.4: g.write(l); k += 1
os.replace(out + ".tmp", out)
json.dump({"chunk": c, "expand_s": te, "rows": n, "rows_tm04": k}, open(f"{O}/chunk{c}.json", "w"))
shutil.rmtree(S); print("chunk", c, n, k)
