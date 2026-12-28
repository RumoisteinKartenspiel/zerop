#!/bin/bash
# TIMEOUT: 20000
# E30a (2026-12-28): bring /dev/shm/zerop_master under its 150 GB budget without losing anything. Finished intermediates of 15-17 December are compressed in place (zstd, tested before the original
# is removed); restore with "zstd -d --rm FILE.zst". Not touched: everything that e_tm.py, e4_recall.py, e24_eval.py, e25_eval.py and the paper scripts read (*.r3d.tsv, fs_*, hb75, e24, v2, fs_scope, runs/fe6_all_k1000_m2_g35_tmf_r1.tsv).
S=/dev/shm/zerop_master; O=/home/noahh/frontier_testbed/zerop_master/e_review/nm/e30; mkdir -p $O; cd $S || exit 1
Z=/home/noahh/frontier_testbed/env/bin/zstd; [ -x $Z ] || Z=$(command -v zstd) || exit 1
echo "before $(du -s --block-size=1G $S | cut -f1) GB $(date -Is)" >> $O/shm.txt
{ find runs simp h1b x1 -type f -name '*.tsv' ! -name 'fe6_all_k1000_m2_g35_tmf_r1.tsv'; find p1f2 p1f3 p1f5 p1hb p1u5 p1w2l p1w5 p1w75 p1m5 p1m5w p1m75w p1f s1_1M s1_2M s1_5M s1_75M -type f \( -name '*.swall.tsv' -o -name '*.cands' \); find p1c p1i -type f -name '*.feat_u8'; } | sort > $O/files.txt
one() { f=$1; [ -s "$f" ] || exit 0; [ $(( $(date +%s) - $(stat -c %Y "$f") )) -gt 259200 ] || exit 0; fuser -s "$f" 2>/dev/null && exit 0
  nice -n 19 $Z -q -f -6 -T2 "$f" -o "$f.zst" && $Z -tq "$f.zst" && touch -r "$f" "$f.zst" && rm -f "$f" || { rm -f "$f.zst"; echo "kept $f" >> $O/notes.txt; }; }
export -f one; export Z O; xargs -a $O/files.txt -P 10 -I{} bash -c 'one "$1"' _ {}
echo "after $(du -s --block-size=1G $S | cut -f1) GB $(date -Is)" >> $O/shm.txt; cat $O/shm.txt; date -u +%FT%TZ > $O/E30a_DONE
