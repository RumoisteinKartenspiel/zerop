# TIMEOUT: 10800
# Why does the engine stream at 5 M? Engine v9 = v8 + ZP_DEBUG_PLAN (prints the VRAM plan: free memory, fixed buffers, target
# bytes, residency decision). Runs: 0.5 M union (resident, reference), then the 5 M union candidate DB (expanded here, one
# expansion at a time) with the default batch and with --batch-q 16 (smaller fixed buffers), 3D on 5k, timed; lists compared.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp ZP_DEBUG_PLAN=1
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
O=$W/phase8/plan_debug; E=/dev/shm/zerop_master/pd; mkdir -p $O $E; SDB=/home/noahh/frontier_testbed/data/prep/db/scope40; ENG=$W/bin_fe/zerop_fe_gpu_v9
STOCK="--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --aa-weight 1.4 --rev --comp-bias --rescore3d --tm-fast1 --no-exclude-self --max-out 1000"
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu.csv
bash $W/jobs/p8s_build.sh || exit 1
[ -s $E/c05.done ] || { $P $W/phase8/e2e_cands.py u20_wccn10k_gp10k@500000 20000 $E/c05 && echo ok > $E/c05.done; } || exit 1
$ENG search $QDB /dev/shm/zerop_master/p8s_500000/afdb $E/h05.tsv --cands-tsv $E/c05_afdb.cands --topk 20000 --rescore-topn 5000 $STOCK --bound-scan-max-res 0 --timing-json $O/u20_w5k_05.timing.json > $O/u20_w5k_05.log 2>&1 || exit 1
U=dump50k.u20_wccn10k_gp10k@5000000; XA=$W/scratch/pd_5M; mkdir -p $XA
if [ ! -s $XA/afdb.meta ]; then
  while [ $(du -s --block-size=1G $W | cut -f1) -gt 75 ]; do sleep 60; done
  $P -c "
import numpy as np
t = np.load('contam/$U.npz')['top']; u = np.unique(t[t >= 0]); np.savetxt('$XA/ids.txt', u, fmt='%d'); print(len(u))" > $XA/ids.log || exit 1
  while pgrep -u $(id -u) -f "zerop_compact_v1 expand" > /dev/null; do sleep 30; done
  ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $XA/ids.txt $XA/afdb --gpu > $XA/expand.log 2>&1 || exit 1
fi
[ -s $E/c5.done ] || { $P $W/phase8/e2e_cands.py $U 20000 $E/c5 && echo ok > $E/c5.done; } || exit 1
for bq in default 16; do x=""; [ $bq = 16 ] && x="--batch-q 16"
  for r in 1 2; do t=u20_w5k_5M_bq${bq}_r$r; [ -s $O/$t.timing.json ] && continue
    $ENG search $QDB $XA/afdb $E/$t.tsv --cands-tsv $E/c5_afdb.cands --topk 20000 --rescore-topn 5000 $STOCK --bound-scan-max-res 0 $x --timing-json $O/$t.timing.json.tmp > $O/$t.log 2>&1 || exit 1
    mv $O/$t.timing.json.tmp $O/$t.timing.json
  done
done
cmp <(sort $E/u20_w5k_5M_bqdefault_r1.tsv | cut -f1-3) <(sort $E/u20_w5k_5M_bq16_r1.tsv | cut -f1-3) > $O/cmp.txt 2>&1; echo "cmp rc $?" >> $O/cmp.txt
rm -rf $E $XA
exit 0
