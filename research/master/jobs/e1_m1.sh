# TIMEOUT: 21600
# E1 (review 2026-12-16, owner-approved): M1 = t0 + CSLS only (no z3, no WCCN), gate 35, tm-fast1.
# (a) SCOPe40 engine K1000/K2000 (v6), TEST headline with CIs vs 0p stock and Foldseek-GPU; (b) CATH q1000;
# (c) M1 + middle 10k (3D on 1k / 3k, swn) at 0.5 M (set A + hold-out B), 5 M, 7.5 M; paired CIs on the 0p-TM truth.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
E=$W/bin_fe/zerop_fe_gpu_v6; O=$W/e_review/e1; mkdir -p $O /dev/shm/zerop_master/e1
nvidia-smi --query-gpu=index,name,uuid --format=csv > $O/gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu.csv
bash $W/jobs/p2_inputs.sh || exit 1
# (a) SCOPe
for k in 1000 2000; do t=fe6_all_k${k}_t0cs0.5k50_g35_tmf
  $W/jobs/runjob.sh $O $t $E all --topk $k --s1-bias /dev/shm/zerop_master/p2/rt_w0_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 || exit 1; done
FSS=/dev/shm/zerop_master/fs_scope
[ -s $O/headline_m1.json ] || $P $W/bin/headline.py $O/headline_m1 up_gpu_all_k1000_r3d1_aa1.4_1 fs:$FSS/fsgpu_default_scope.tsv:2 fs:$FSS/fsgpu_maxall_einf_scope.tsv:2 -- fe6_all_k1000_t0cs0.5k50_g35_tmf fe6_all_k2000_t0cs0.5k50_g35_tmf fe3_all_k1000_sx0.5_cs0.5k50_g35_tmf > $O/headline_m1.log 2>&1 || echo "headline failed (see log)" >> $O/notes.txt
# (b) CATH
HC=$W/h_cath; RC=/dev/shm/zerop_master/h_cath/runs; S=/dev/shm/zerop_master/e1
[ -s $S/cath_rt_w0.0_k50.f32 ] || OMP_NUM_THREADS=16 $P $W/phase2/make_cath_inputs.py $S 0 || exit 1
for k in 1000 2000; do t=fe6_cath_k${k}_t0cs0.5_g35_tmf
  [ -s $RC/$t.tsv ] || { $E search $HC/queries_q1000.txt $HC/data/db/cath40 $RC/$t.tsv.tmp --topk $k --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --timing-json $O/$t.timing.json --s1-bias $S/cath_rt_w0.0_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 > $O/$t.log 2>&1 && mv $RC/$t.tsv.tmp $RC/$t.tsv; } || exit 1
  [ -s $O/eval_$t.json ] || $P -I $HC/scripts/zeval.py $RC/$t.tsv --json $O/eval_$t.json --ref $RC/gpu_top1000_r3d_aa14.tsv --ref $RC/fsgpu_default_cath.tsv --ref $RC/fsgpu_maxall_einf_cath.tsv --ref $RC/fe3_cath_k${k}_sx0.5_cs0.5k50_g35_tmf.tsv > $O/eval_$t.log 2>&1 || echo "cath eval $t failed" >> $O/notes.txt
done
# (c) scale dumps (same CSLS settings as the other scale dumps: 20k reference sample, k 5)
m=t0+csls
for n in 500000 5000000 all; do [ -s "contam/dump50k.$m@$n.npz" ] || $P scale_recall.py contam/dump50k_runs_e1.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes $n --methods $m --dump-top contam/dump50k --dump-n 300 > $O/scale_recall_$n.log 2>&1 || exit 1; done
[ -s "contam/dump50kB.$m@500000.npz" ] || $P scale_recall.py contam/dump50kB_runs_e1.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes 500000 --methods $m --dump-top contam/dump50kB --dump-n 300 --dump-seed 5 --dump-exclude contam/dump.t0@500000.npz > $O/scale_recall_B.log 2>&1 || exit 1
$P -c "
import numpy as np
a=np.load('contam/dump50kB.t0+csls@500000.npz')['qsel']; b=np.load('contam/dump50kB.sum0.5-wccn0.1+csls@500000.npz')['qsel']; assert (a==b).all(), 'hold-out B query set differs'
a=np.load('contam/dump50k.t0+csls@500000.npz')['qsel']; b=np.load('contam/dump.t0@500000.npz')['qsel']; assert (a==b).all(), 'set A query set differs'" || exit 1
bash $W/jobs/p8s_build.sh || exit 1; ADB=/dev/shm/zerop_master/p8s_500000/afdb
for n3 in 1000 3000; do
  o=$O/middle2_A_${m}_K10000_r3d$n3.json; [ -s $o ] || MIDDLE_DIR=/dev/shm/zerop_master/e1_05 MID_VARIANTS=swn MID_R3D_N=$n3 $P middle2.py "dump50k.$m@500000" 10000 $ADB $QDB $o > $o.log 2>&1 || exit 1
  o=$O/middle2_B_${m}_K10000_r3d$n3.json; [ -s $o ] || MIDDLE_DIR=/dev/shm/zerop_master/p1hb MID_VARIANTS=swn MID_R3D_N=$n3 $P middle2.py "dump50kB.$m@500000" 10000 $ADB /dev/shm/zerop_master/p1hb/qB $o > $o.log 2>&1 || exit 1
done
mid_big() {  # mid_big SIZE SFX MIDDLE_DIR : expand the top-10k candidates, middle with 3D on 1k and 3k
  local n=$1 sfx=$2 md=$3; [ -s $O/middle2_${sfx}_${m}_K10000_r3d3000.json ] && return 0
  local X=$W/scratch/e1_${sfx}; mkdir -p "$X"
  [ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/dump50k.$m@$n.npz')['top'][:, :10000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || return 1
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || return 1
  for n3 in 1000 3000; do o=$O/middle2_${sfx}_${m}_K10000_r3d$n3.json
    [ -s $o ] || MIDDLE_DIR=$md MID_VARIANTS=swn MID_R3D_N=$n3 $P middle2.py "dump50k.$m@$n" 10000 $X/afdb $QDB $o > $o.log 2>&1 || return 1; done
  rm -rf "${X:?}"; rm -f "${md:?}"/*.cands
}
mid_big 5000000 5M /dev/shm/zerop_master/e1_5M || exit 1
mid_big all 75M /dev/shm/zerop_master/e1_75M || exit 1
$P e_paired.py $O/paired_05A.json 05A 't0\+csls' fsgpu_default_500000,fsgpu_ms10k_500000,fsgpu_ms10keinf_500000,fs_exh_500000 > $O/paired_05A.txt 2>&1 || exit 1
$P e_paired.py $O/paired_05B.json 05B 't0\+csls' fsgpu_default_B,fsgpu_ms10k_B,fs_exhinf_B > $O/paired_05B.txt 2>&1 || exit 1
$P e_paired.py $O/paired_5M.json 5M 't0\+csls' fsgpu_default_5000000,fsgpu_ms10k_5000000,fsgpu_einf_5000000,fsgpu_ms10keinf_5000000,fs_exhinf_5000000 > $O/paired_5M.txt 2>&1 || exit 1
$P e_paired.py $O/paired_75M.json 75M 't0\+csls' fs_gpu_default_all,fs_gpu_ms10k_all,fs_gpu_einf_all,fs_gpu_ms10keinf_all,fs_exhinf_all > $O/paired_75M.txt 2>&1 || exit 1
date -u +%FT%TZ > $O/DONE; exit 0
