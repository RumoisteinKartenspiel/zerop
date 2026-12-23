#!/bin/bash
# E25 (2026-12-23): the search of the paper on SCOPe40 and CATH S40, CPU only. Settings fixed before the run, as at 7.5 million entries: Foldseek string search without C-alpha, best 10,000 of the ungapped scan
# (here Foldseek's CPU version of the same scan), coarse trace (codec model of the AlphaFold database), best 3,000 realigned, ranked by TM-score of the query. Second setting: 1,000 candidates, as the other tools.
# usage: bench.sh scope|cath
set -e; W=/home/noahh/frontier_testbed/zerop_master; R=$W/phase3/rs; SH=/dev/shm/zerop_master; B=$1; X=$SH/e25_$B; O=$W/e_review/nm/e25; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_VISIBLE_DEVICES=""; TH=48
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; Z=$W/h_codec/bin/zcodec_v2; MOD=$W/h_codec/models/v1_d0.45_afdb.zcm; mkdir -p $X $O
if [ $B = scope ]; then DB=$SH/fs_scope/db; Q=$DB; EX=$SH/h_codec/db/exact/raw.coords.bin; else DB=$W/h_cath/data/fsdb/cath40; Q=$SH/h_cath/fs/q1000; EX=$X/exact.coords.bin; [ -s $EX ] || $Z fs2coords $DB $EX --mod 1 --rem 0; fi
[ -s $X/pad.done ] || { $FG makepaddedseqdb $DB $X/pad --threads 16 -v 1 && echo ok > $X/pad.done; }
[ -s $X/store.zcd ] || $Z encode $MOD $EX $X/store --beam 8 --kappa 0.2 --threads $TH > $O/encode_$B.json
[ -s $X/store.z3d ] || { $P - $X $EX <<'P'
import sys, struct, numpy as np
X, ex = sys.argv[1:]; b = open(ex, "rb").read(); n = struct.unpack("i", b[:4])[0]; p = 4; nm = {}
for i in range(n): k = struct.unpack("i", b[p:p + 4])[0]; s = b[p + 4:p + 4 + k].decode(); L = struct.unpack("i", b[p + 4 + k:p + 8 + k])[0]; nm[s] = i; p += 8 + k + 14 * L
keys = [int(l.split()[0]) for l in open(X + "/pad.index")]; lk = {int(l.split("\t")[0]): l.split("\t")[1] for l in open(X + "/pad.lookup")}; o = np.full(max(keys) + 1, 0xffffffff, np.uint32); miss = 0
for k in keys:
    v = nm.get(lk[k]); miss += v is None
    if v is not None: o[k] = v
assert miss == 0, miss; o.tofile(X + "/k2i.u32"); print("entries", n, "padded", len(keys), "without coordinates", miss)
P
  OMP_NUM_THREADS=$TH $R/zload pack $X/k2i.u32 $X/pad_ss $X/store; }
$R/zload load $MOD $X/mem $TH $X/store | tee $O/load_$B.json
for K in 10000 1000; do rm -rf $X/s$K; mkdir -p $X/s$K; nice -n 19 $FG search $Q $X/mem $X/s$K/aln $X/s$K/tmp --threads $TH -a --prefilter-mode 1 --max-seqs $K -e inf > $O/search_${B}_$K.log 2>&1; rm -rf $X/s$K/tmp
  for m in "dp 2 3000" "fast 0 0"; do set -- $m; nice -n 19 $R/zresc $MOD $X/mem.key2id.u32 $X/s$K/aln $Q.lookup $EX $X/${B}_${K}_$1.tsv $TH $2 $3 1000 $X/store | tee $O/zresc_${B}_${K}_$1.json; done
  $P - $X $K $Q.lookup $X/${B}_${K}_string.tsv <<'P'
import sys, glob, os, numpy as np, struct
X, K, ql, out = sys.argv[1:]; a = X + f"/s{K}/aln"; D = b"".join(open(f, "rb").read() for f in ([a] if os.path.exists(a) else sorted(glob.glob(a + ".[0-9]*"), key=lambda s: int(s.rsplit(".", 1)[1]))))
k2 = np.fromfile(X + "/mem.key2id.u32", np.uint32); import subprocess
ex = {}; qn = {int(l.split("\t")[0]): l.split("\t")[1] for l in open(ql)}; names = [None] * len(k2); lk = {int(l.split("\t")[0]): l.split("\t")[1] for l in open(X + "/pad.lookup")}; o = np.fromfile(X + "/k2i.u32", np.uint32)
for k, i in enumerate(o):
    if i != 0xffffffff: names[i] = lk[k]
with open(out, "w") as f:
    for l in open(a + ".index"):
        q, s, n = map(int, l.split())
        for r in D[s:s + n - 1].decode().splitlines()[:1000]: t = r.split("\t", 2); f.write(f"{qn[q]}\t{names[k2[int(t[0])]]}\t{t[1]}\n")
P
  rm -rf $X/s$K; done
cp $X/${B}_*.tsv $O/; ls -la $O | grep $B
