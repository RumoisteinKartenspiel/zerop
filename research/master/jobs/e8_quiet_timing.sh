# TIMEOUT: 43200
# NOSTEAL
# E8 (owner 2026-12-16: speed counts): quiet re-timing of the SCOPe40 engine rows (M0 / M1 / M2 / M2-WCCN at K500 / 1000 /
# 2000, 3 repeats). The e7 repeats ran while another queue shared GPU 6. Each run starts only when no other process uses
# this GPU (waits up to 2 h per run, then runs anyway and marks the record 'shared').
cd /home/noahh/frontier_testbed/zerop_master/phase1
W=/home/noahh/frontier_testbed/zerop_master; E=$W/bin_fe/zerop_fe_gpu_v6; O=$W/e_review/e8; mkdir -p $O; X2=/dev/shm/zerop_master/p2; WC=/dev/shm/zerop_master/p2w
bash $W/jobs/p2_inputs.sh || exit 1
quiet() { for i in $(seq 240); do n=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .); [ "$n" -eq 0 ] && return 0; sleep 30; done; return 1; }
for r in 1 2 3; do for k in 500 1000 2000; do for v in m0 m1 m2 m2w; do t=fe6_all_k${k}_${v}_g35_tmf_r$r
  case $v in m0) X="";; m1) X="--s1-bias $X2/rt_w0_k50.f32 --s1-bias-w 0.5";; m2) X="--s1-extra $X2/s1x_w0.5.t.f16 $X2/s1x_w0.5.q.f16 --s1-bias $X2/rt_w0.5_k50.f32 --s1-bias-w 0.5";;
    m2w) [ -s $WC/x.t.f16 ] || continue; X="--db $WC/scope40 --s1-extra $WC/x.t.f16 $WC/x.q.f16 --s1-extra-dim 256 --s1-bias $WC/rt_k50.f32 --s1-bias-w 0.5";; esac
  [ -s $O/$t.json ] && continue
  if quiet; then st=quiet; else st=shared; fi
  $W/jobs/runjob.sh $O $t $E all --topk $k $X --gate-thresh 35 --tm-fast1 || echo "run $t failed" >> $O/notes.txt
  echo -e "$t\t$st\t$(date -u +%FT%TZ)\t$(cut -d' ' -f1 /proc/loadavg)" >> $O/quiet.tsv
done; done; done
date -u +%FT%TZ > $O/DONE; exit 0
