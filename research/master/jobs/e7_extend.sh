# TIMEOUT: 43200
# E7 (owner 2026-12-16: more extensive): (1) SCOPe40 engine K500 / K1000 / K2000 for M0 (0p + gate), M1 (t0+CSLS), M2
# (sum+CSLS), M2-WCCN, 3 timed repeats each, v6, GPU of this lane; TEST headline vs 0p stock and Foldseek-GPU default/max;
# (2) CATH K500 / K1000 / K2000 for M1; (3) M1 middle with 3D on 5k at 0.5 M (A, B). Waits for e1_m1 to finish (inputs).
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn
W=/home/noahh/frontier_testbed/zerop_master; E=$W/bin_fe/zerop_fe_gpu_v6; O=$W/e_review/e7; mkdir -p $O; X2=/dev/shm/zerop_master/p2; WC=/dev/shm/zerop_master/p2w
bash $W/jobs/p2_inputs.sh || exit 1
TAGS=""
for k in 500 1000 2000; do for r in 1 2 3; do
  for v in m0 m1 m2 m2w; do t=fe6_all_k${k}_${v}_g35_tmf_r$r; TAGS="$TAGS $t"
    case $v in m0) X="";; m1) X="--s1-bias $X2/rt_w0_k50.f32 --s1-bias-w 0.5";; m2) X="--s1-extra $X2/s1x_w0.5.t.f16 $X2/s1x_w0.5.q.f16 --s1-bias $X2/rt_w0.5_k50.f32 --s1-bias-w 0.5";;
      m2w) [ -s $WC/x.t.f16 ] || continue; X="--db $WC/scope40 --s1-extra $WC/x.t.f16 $WC/x.q.f16 --s1-extra-dim 256 --s1-bias $WC/rt_k50.f32 --s1-bias-w 0.5";; esac
    $W/jobs/runjob.sh $O $t $E all --topk $k $X --gate-thresh 35 --tm-fast1 || echo "run $t failed" >> $O/notes.txt
  done; done; done
FSS=/dev/shm/zerop_master/fs_scope; R1=$(for t in $TAGS; do case $t in *_r1) [ -s /dev/shm/zerop_master/runs/$t.tsv ] && echo $t;; esac; done)
[ -s $O/headline_e7.json ] || $P $W/bin/headline.py $O/headline_e7 up_gpu_all_k1000_r3d1_aa1.4_1 fs:$FSS/fsgpu_default_scope.tsv:2 fs:$FSS/fsgpu_maxall_einf_scope.tsv:2 -- $R1 > $O/headline_e7.log 2>&1
HC=$W/h_cath; RC=/dev/shm/zerop_master/h_cath/runs; S=/dev/shm/zerop_master/e1
[ -s $S/cath_rt_w0.0_k50.f32 ] || OMP_NUM_THREADS=16 $P $W/phase2/make_cath_inputs.py $S 0 || exit 1
for k in 500 1000 2000; do for r in 1 2 3; do t=fe6_cath_k${k}_t0cs0.5_g35_tmf_r$r
  [ -s $O/$t.timing.json ] || { $E search $HC/queries_q1000.txt $HC/data/db/cath40 $RC/$t.tsv.tmp --topk $k --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d --timing-json $O/$t.timing.json --s1-bias $S/cath_rt_w0.0_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1 > $O/$t.log 2>&1 && mv $RC/$t.tsv.tmp $RC/$t.tsv; }
  [ $r = 1 ] && [ ! -s $O/eval_$t.json ] && $P -I $HC/scripts/zeval.py $RC/$t.tsv --json $O/eval_$t.json --ref $RC/gpu_top1000_r3d_aa14.tsv --ref $RC/fsgpu_default_cath.tsv --ref $RC/fsgpu_maxall_einf_cath.tsv > $O/eval_$t.log 2>&1
done; done
m=t0+csls; ADB=/dev/shm/zerop_master/p8s_500000/afdb; bash $W/jobs/p8s_build.sh || exit 1
if [ -s contam/dump50k.$m@500000.npz ]; then
  o=$O/middle2_A_${m}_K10000_r3d5000.json; [ -s $o ] || MIDDLE_DIR=/dev/shm/zerop_master/e1_05 MID_R3D_N=5000 $P middle2.py "dump50k.$m@500000" 10000 $ADB /dev/shm/zerop_master/p1c/dump.t0@500000_q $o > $o.log 2>&1
  o=$O/middle2_B_${m}_K10000_r3d5000.json; [ -s $o ] || MIDDLE_DIR=/dev/shm/zerop_master/p1hb MID_R3D_N=5000 $P middle2.py "dump50kB.$m@500000" 10000 $ADB /dev/shm/zerop_master/p1hb/qB $o > $o.log 2>&1
fi
$P e_paired.py $O/paired_05B_all.json 05B 'dump50kB\.(t0\+csls|sum0\.5\+csls|sum0\.5-wccn)' fsgpu_default_B,fsgpu_ms10k_B,fs_exhinf_B > $O/paired_05B_all.txt 2>&1
date -u +%FT%TZ > $O/DONE; exit 0
