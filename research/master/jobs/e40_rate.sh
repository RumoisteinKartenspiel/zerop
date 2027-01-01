#!/bin/bash
# E40 (2027-01-01): ranking accuracy against the size of the C-alpha trace. The same string-search candidates and alignments (E24, 10,000 per query, sets A and B) are ranked again with traces coded at steps of 0.3 to 2 A
# and with the original coordinates; ranking as in the paper (phase3/rs/tmr: superposition, two rounds of dynamic programming on the best 3,000). Trace size: --aa 0, all candidates (2.8 million AlphaFold entries).
W=/home/noahh/frontier_testbed/zerop_master; B=/home/noahh/frontier_testbed/ram_backup/zerop_master; X=/dev/shm/zp; O=$W/e_review/nm/e40; Z=$W/h_codec/bin/zcodec; TH=64; export CUDA_VISIBLE_DEVICES="" TMPDIR=$X/tmp
SC=$B/h_codec/db/exact/raw.coords.bin; T=$W/phase3/rs/tmr
rk() { for s in A B; do [ -s $X/$1.$s.tsv ] || nice -n 5 $T $SC $B/e24/aln$s.tsv $X/$1.$s.tsv $TH 2 3000 ${SEEDS:-1} $2 $3 2>&1 | tail -2; done; }
rk exact $X/exact.coords.bin $SC
for d in ${STEPS:-0.45 0.3 0.6 1.0 1.5 2.0}; do case $d in 0.3|0.45|0.6) M=$W/h_codec/models/v1_d${d}_afdb.zcm;; *) M=$X/m_$d/model.zcm;; esac
  [ -s $X/$d.B.tsv ] && continue
  for p in exact scope; do [ $p = exact ] && I=$X/exact.coords.bin || I=$SC; nice -n 5 $Z encode $M $I $X/st_${p}_$d --aa 0 --threads $TH --report $O/enc_${p}_$d.json || exit 1; nice -n 5 $Z decode $M $X/st_${p}_$d $X/dec_${p}_$d.bin --threads $TH || exit 1; done
  rk $d $X/dec_exact_$d.bin $X/dec_scope_$d.bin; rm -f "${X:?}"/st_*_"${d:?}".* "${X:?}"/dec_*_"${d:?}".bin; done
date -Is > $O/RANK_DONE
