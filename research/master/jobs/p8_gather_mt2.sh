# TIMEOUT: 7200
# (v11: the 3D-stage coordinate gather also uses --gather-threads)
# Host-side gather at scale: engine v10 adds --gather-threads T (candidate residues copied into the staging slot by T
# threads; v8 = 1). Streaming forced on the 0.5 M DB with --max-block-bytes 268435456 (the path the engine takes at 5 / 7.5 M),
# GPU-prefilter union 20k, 3D on 5k, 300 TEST queries, AFDB part. v8 streaming vs v10 with T = 1 / 4 / 8 / 16 (2 repeats),
# lists must be identical; plus v10 resident (reference). Borrowed A40, GPU recorded.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q; ADB=/dev/shm/zerop_master/p8s_500000/afdb
O=$W/phase8/gather_mt2; E=/dev/shm/zerop_master/gmt2; mkdir -p $O $E
STOCK="--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --aa-weight 1.4 --rev --comp-bias --rescore3d --tm-fast1 --no-exclude-self --max-out 1000 --topk 20000 --rescore-topn 5000 --bound-scan-max-res 0"
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu.csv
bash $W/jobs/p8s_build.sh || exit 1
[ -s $E/c.done ] || { $P $W/phase8/e2e_cands.py u20_wccn10k_gp10k@500000 20000 $E/c && echo ok > $E/c.done; } || exit 1
for x in v11:res:1 v11:str:1 v11:str:8 v11:str:16; do IFS=: read b m T <<< "$x"
  for r in 1 2; do t=${b}_${m}_T${T}_r$r; [ -s $O/$t.timing.json ] && continue
    ex=""; [ $m = str ] && ex="--max-block-bytes 268435456"; [ $b != v8 ] && ex="$ex --gather-threads $T"
    $W/bin_fe/zerop_fe_gpu_$b search $QDB $ADB $E/$t.tsv --cands-tsv $E/c_afdb.cands $STOCK $ex --timing-json $O/$t.timing.json.tmp > $O/$t.log 2>&1 || exit 1
    mv $O/$t.timing.json.tmp $O/$t.timing.json
    cmp -s <(cut -f1-3 $E/$t.tsv) <(cut -f1-3 $E/v11_res_T1_r1.tsv) && echo "$t identical" >> $O/agree.txt || echo "$t DIFFERS" >> $O/agree.txt
  done
done
rm -rf $E
exit 0
