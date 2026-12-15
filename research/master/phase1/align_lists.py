"""Phase 1 direction (4): align other tools' hit lists with 0p so they can enter the union structure truth.
The dense 0.5 M truth keeps only the SW top 3000 per query; Foldseek's best AFDB hits (Foldseek TM up to 0.88) are often
outside it, so lists that are not SW-ranked were judged against an incomplete truth. This aligns + 3D-rescores (0p, stock
flags, tm-fast1, no gate) the top N of a hit TSV (query, target, score, ...) on SCOPe40 and on the 0.5 M AFDB expanded DB;
truth_eval.py reads every /dev/shm/zerop_master/p1f*/*.r3d.tsv as extra truth.
usage: align_lists.py HITS_TSV N OUT_TAG   (GPU: queue job)"""
import sys, os, json, subprocess
hits, N, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
W = "/home/noahh/frontier_testbed/zerop_master"; S = "/dev/shm/zerop_master/p1f3"; os.makedirs(S, exist_ok=True)
ENG = W + "/bin_fe/zerop_fe_gpu_v5"; SDB = "/home/noahh/frontier_testbed/data/prep/db/scope40"; ADB = "/dev/shm/zerop_master/p8s_500000/afdb"
QDB = "/dev/shm/zerop_master/p1c/dump.t0@500000_q"
qn = set(l.strip() for l in open("/dev/shm/zerop_master/p8s_500000/q.names"))
H = {}
for l in open(hits):
    p = l.rstrip("\n").split("\t"); q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
    if q in qn and t != q: H.setdefault(q, []).append((float(p[2]), t))
for part, db, isa in (("scope", SDB, False), ("afdb", ADB, True)):
    cf = f"{S}/{tag}_{part}.cands"; out = f"{S}/{tag}_{part}.r3d.tsv"
    if os.path.exists(out): continue
    with open(cf, "w") as f:
        for q, lst in H.items():
            for s, t in sorted(lst, reverse=True)[:N]:
                if t.startswith("AF-") == isa: f.write(f"{q}\t{t}\n")
    c = [ENG, "search", QDB, db, out + ".tmp", "--cands-tsv", cf, "--topk", str(N), "--max-out", str(N), "--no-exclude-self",
         "--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1", "--csls", "0", "--aa-weight", "1.4",
         "--rev", "--comp-bias", "--rescore3d", "--tm-fast1", "--timing-json", f"{S}/{tag}_{part}.timing.json"]
    subprocess.run(c, check=True); os.replace(out + ".tmp", out)
print("aligned", tag, len(H), "queries")
