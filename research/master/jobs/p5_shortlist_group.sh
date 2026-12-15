# TIMEOUT: 3600
# phase 5: shortlist decode + Stage-2 descriptors from the compact store with shortlists of G queries decoded in one
# launch (ZC_SL_GROUP; batched search). One-thread-per-entry decoding fills under 1 % of the GPU for a single 1000-entry
# shortlist; batching is the proposed speed-up. AFDB 150k store (G 1/8/32/128) and SCOPe (G 1/4/11), K = 1000. GPU 6 alone.
H=/home/noahh/frontier_testbed/zerop_master/h_codec; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; O=/home/noahh/frontier_testbed/zerop_master/phase5/group
B=/home/noahh/frontier_testbed/zerop_master/phase5/bin/zcodec_gpu_slg; mkdir -p $O; export TMPDIR=/dev/shm/zerop_master/tmp ZC_NULL_TABLE=$T/null_moments.f64 ZC_PROJ=$T/tier0_proj.f32; mkdir -p $TMPDIR/p5g; cd $H
for G in 1 8 32 128; do
  [ -s $O/afdb_k1000_g$G.json ] || { ZC_SL_GROUP=$G $B decode models/v1_d0.37_afdb.zcm /dev/shm/zerop_master/h_codec/afdb/a0.37_b8/store $TMPDIR/p5g/x.bin --gpu --reps 1 --shortlist 1000 --nq 50 > $O/afdb_k1000_g$G.json.tmp 2> $O/afdb_k1000_g$G.log && mv $O/afdb_k1000_g$G.json.tmp $O/afdb_k1000_g$G.json; }
done
for G in 1 4 11; do
  [ -s $O/scope_k1000_g$G.json ] || { ZC_SL_GROUP=$G $B decode models/v1_d0.37_dev.zcm points/d0.37_b8/store $TMPDIR/p5g/x.bin --gpu --reps 1 --shortlist 1000 --nq 50 > $O/scope_k1000_g$G.json.tmp 2> $O/scope_k1000_g$G.log && mv $O/scope_k1000_g$G.json.tmp $O/scope_k1000_g$G.json; }
done
rm -rf $TMPDIR/p5g
