# TIMEOUT: 7200
# zerop v2: final paired tables (all scales present) and SUMMARY.md (e_summary -> s_summary -> v2_summary)
source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh
cd $W/phase1
for s in 05A 5M 75M; do
  $P e_paired.py $O/scale/paired_$s.json.new $s '^v2' fsgpu_default_500000,fsgpu_ms10k_500000,fsgpu_default_5000000,fs_gpu_default_all,fs_gpu_einf_all,fs_gpu_ms10k_all,fs_exhinf_all,p1f2:dump50k.sum0.5+csls@500000_K10000_swn_r3d3000,p1m5:dump50k.sum0.5+csls@5000000_K10000_swn_r3d3000,p1w75:dump50k.sum0.5+csls@all_K10000_swn_r3d3000 > $O/scale/paired_$s.log 2>&1 && mv $O/scale/paired_$s.json.new $O/scale/paired_$s.json
done
$P $W/phase1/e_aggregate.py; $P $W/phase1/e_summary.py || exit 1
