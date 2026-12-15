# TIMEOUT: 7200
# phase 1 direction (4): Foldseek 0.5 M hit lists with corrected AFDB target names (phase8/fs_fix_names.py: the subset
# header DB was not subset), 0p-aligned top 1000 so the structure truth and Foldseek's structure precision use the
# right entries. Validation: 0p TM vs Foldseek's alntmscore on the same pairs (should agree if the names are right).
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
S=/dev/shm/zerop_master/fs_scale; F=/dev/shm/zerop_master/fs_fixed; mkdir -p $F
bash /home/noahh/frontier_testbed/zerop_master/jobs/p8s_build.sh || exit 1
for t in fs_exh_500000 fs_default_500000 fs_s4_500000 fs_s9.5ms10k_500000; do
  [ -s $S/$t.tsv ] || continue
  [ -s $F/$t.tsv ] || $P ../phase8/fs_fix_names.py $S/$t.tsv $F/$t.tsv $S/afdb_500000.keys || exit 1
  $P align_lists.py $F/$t.tsv 1000 fsfix_$t || exit 1
done
$P - <<'PY' > /home/noahh/frontier_testbed/zerop_master/phase1/truth/fsfix_validation.txt
import numpy as np, glob, os
for t in ("fs_exh_500000", "fs_default_500000"):
    for tag, src in (("fixed", f"/dev/shm/zerop_master/fs_fixed/{t}.tsv"), ("original", f"/dev/shm/zerop_master/fs_scale/{t}.tsv")):
        fs = {}
        for l in open(src):
            p = l.rstrip("\n").split("\t")
            if p[1].startswith("AF-"): fs[(p[0], p[1])] = float(p[3])
        r3 = f"/dev/shm/zerop_master/p1f3/{'fsfix_' if tag == 'fixed' else ''}{t}_afdb.r3d.tsv"
        if not os.path.exists(r3): continue
        a, b = [], []
        for l in open(r3):
            p = l.split("\t")
            if (p[0], p[1]) in fs: a.append(fs[(p[0], p[1])]); b.append(float(p[4]))
        a, b = np.array(a), np.array(b)
        print(t, tag, "pairs", len(a), "corr(Foldseek TM, 0p TM)", round(float(np.corrcoef(a, b)[0, 1]), 3) if len(a) > 2 else None,
              "share 0p TM>=0.5 among Foldseek TM>=0.5", round(float(((b >= 0.5) & (a >= 0.5)).sum() / max(1, (a >= 0.5).sum())), 3))
PY
