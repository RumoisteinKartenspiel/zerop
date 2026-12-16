# TIMEOUT: 5400
# Hold-out B with the engine as the tool runs it (v8, middle stage inside the engine: --rescore-topn N picks the top N by
# SW/sqrt(min L) for 3D): fast K500, default K1000, sensitive K2000 (3D 1000), middle 10k (3D 1k / 3k / 5k), GPU-prefilter
# union 20k (3D 3k / 5k), 0.5 M. Lists to p1hb (eng_*), evaluated by holdB_eval with the same truth.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; MD=/dev/shm/zerop_master/p1hb; QB=$MD/qB; ADB=/dev/shm/zerop_master/p8s_500000/afdb; SDB=/home/noahh/frontier_testbed/data/prep/db/scope40
E=/dev/shm/zerop_master/hbe; mkdir -p $E
STOCK="--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --aa-weight 1.4 --rev --comp-bias --rescore3d --tm-fast1 --no-exclude-self --max-out 1000"
bash $W/jobs/p8s_build.sh || exit 1
V=dump50kB.sum0.5-wccn0.1+csls@500000; U=dump50kB.u20_wccn10k_gp10k@500000
python_cands() { $P - "$1" "$2" "$3" <<'PY'
import sys, numpy as np
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
tag, K, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; W = "/home/noahh/frontier_testbed/zerop_master"; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
z = np.load(f"{W}/phase1/contam/{tag}.npz"); top = z["top"][:, :K]; names = V.scope_names(); keys = np.load(D + "/vec/afdb.z3i8.keys.npy")
want = set(int(keys[r]) for r in np.unique(top[top >= 0])); k2n = {}
for l in open(D + "/fsdb/afdb50.lookup"):
    k, n, _ = l.split("\t")
    if int(k) in want: k2n[int(k)] = n
with open(out + "_scope.cands", "w") as fs, open(out + "_afdb.cands", "w") as fa:
    for qi, q in enumerate(names[i] for i in z["qsel"]):
        for r in top[qi]:
            if r == -(1 << 40): continue
            if r < 0: fs.write(f"{q}\t{names[-1 - r]}\n")
            else: fa.write(f"{q}\t{k2n[int(keys[r])]}\n")
PY
}
for k in 500 1000 2000 10000; do [ -s $E/c_$k.done ] || { python_cands $V $k $E/c_$k && echo ok > $E/c_$k.done; } || exit 1; done
[ -s $E/cu.done ] || { python_cands $U 20000 $E/cu && echo ok > $E/cu.done; } || exit 1
for x in fast_K500:c_500:500:500 default:c_1000:1000:1000 sensitive_K2000:c_2000:2000:1000 middle10k:c_10000:10000:1000 middle10k_w3k:c_10000:10000:3000 middle10k_w5k:c_10000:10000:5000 union_gp20k_w3k:cu:20000:3000 union_gp20k_w5k:cu:20000:5000; do
  IFS=: read nm c k N <<< "$x"; [ -s $MD/eng_$nm@B_K0_swn_afdb.r3d.tsv ] && continue
  for part in scope afdb; do db=$SDB; [ $part = afdb ] && db=$ADB
    $W/bin_fe/zerop_fe_gpu_v8 search $QB $db $E/$nm.$part.tsv --cands-tsv $E/${c}_$part.cands --topk $k --rescore-topn $N $STOCK > $E/$nm.$part.log 2>&1 || exit 1
  done
  for part in scope afdb; do mv $E/$nm.$part.tsv $MD/eng_$nm@B_K0_swn_$part.r3d.tsv; done
done
$P holdB_eval.py holdB/dense_B.tm04.tsv $MD $MD/fs holdB/holdB_eval.json > holdB/holdB_eval.txt 2>&1 || exit 1
rm -rf $E
exit 0
