# TIMEOUT: 14400
# E2 (review 2026-12-16): M2 = sum0.5+csls (no WCCN) + middle 10k with 3D on 3k / 5k at 0.5 M (set A), 5 M, 7.5 M (SW
# tables reused: p1f2 / p1m5 / p1w75), and hold-out B at 0.5 M (3D 1k / 3k / 5k). Paired CIs on the 0p-TM truth.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
O=$W/e_review/e2; mkdir -p $O; m=sum0.5+csls
bash $W/jobs/p8s_build.sh || exit 1; ADB=/dev/shm/zerop_master/p8s_500000/afdb
for n3 in 3000 5000; do o=$O/middle2_A_${m}_K10000_r3d$n3.json
  [ -s $o ] || MIDDLE_DIR=/dev/shm/zerop_master/p1f2 MID_R3D_N=$n3 $P middle2.py "dump50k.$m@500000" 10000 $ADB $QDB $o > $o.log 2>&1 || exit 1; done
[ -s "contam/dump50kB.$m@500000.npz" ] || $P scale_recall.py contam/dump50kB_runs_e2.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes 500000 --methods $m --dump-top contam/dump50kB --dump-n 300 --dump-seed 5 --dump-exclude contam/dump.t0@500000.npz > $O/scale_recall_B.log 2>&1 || exit 1
for n3 in 1000 3000 5000; do o=$O/middle2_B_${m}_K10000_r3d$n3.json
  [ -s $o ] || MIDDLE_DIR=/dev/shm/zerop_master/p1hb MID_R3D_N=$n3 $P middle2.py "dump50kB.$m@500000" 10000 $ADB /dev/shm/zerop_master/p1hb/qB $o > $o.log 2>&1 || exit 1; done
r3d_big() {  # r3d_big SIZE SFX MIDDLE_DIR : expand only the top 5,000 by SW/sqrt(min L) per query, 3D on 3k and 5k
  local n=$1 sfx=$2 md=$3; local sw=$md/dump50k.$m@${n}_K10000_afdb.swall.tsv; [ -s $sw ] || { echo "missing $sw"; return 1; }
  [ -s $O/middle2_${sfx}_${m}_K10000_r3d5000.json ] && return 0
  local X=$W/scratch/e2_${sfx}; mkdir -p "$X"
  [ -s $X/ids.txt ] || $P $W/phase1/e_swn_ids.py "$sw" "$X/ids.txt" 5000 || return 1
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || return 1
  for n3 in 3000 5000; do o=$O/middle2_${sfx}_${m}_K10000_r3d$n3.json
    [ -s $o ] || MIDDLE_DIR=$md MID_R3D_N=$n3 $P middle2.py "dump50k.$m@$n" 10000 $X/afdb $QDB $o > $o.log 2>&1 || return 1; done
  rm -rf "${X:?}"
}
r3d_big 5000000 5M /dev/shm/zerop_master/p1m5 || exit 1
r3d_big all 75M /dev/shm/zerop_master/p1w75 || exit 1
A='sum0\.5\+csls@.*_K10000_swn'
$P e_paired.py $O/paired_05A.json 05A "$A" fsgpu_default_500000,fsgpu_ms10k_500000,fsgpu_ms10keinf_500000,fs_exh_500000 > $O/paired_05A.txt 2>&1 || exit 1
$P e_paired.py $O/paired_05B.json 05B 'dump50kB\.sum0\.5\+csls' fsgpu_default_B,fsgpu_ms10k_B,fs_exhinf_B > $O/paired_05B.txt 2>&1 || exit 1
$P e_paired.py $O/paired_5M.json 5M "$A" fsgpu_default_5000000,fsgpu_ms10k_5000000,fsgpu_einf_5000000,fsgpu_ms10keinf_5000000,fs_exhinf_5000000 > $O/paired_5M.txt 2>&1 || exit 1
$P e_paired.py $O/paired_75M.json 75M "$A" fs_gpu_default_all,fs_gpu_ms10k_all,fs_gpu_einf_all,fs_gpu_ms10keinf_all,fs_exhinf_all > $O/paired_75M.txt 2>&1 || exit 1
date -u +%FT%TZ > $O/DONE; exit 0
