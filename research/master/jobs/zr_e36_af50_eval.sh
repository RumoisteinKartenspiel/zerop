#!/bin/bash
# TIMEOUT: 100000
# NOSTEAL
# E36 (2026-12-28): scoring of E35. The original C-alpha records of all hits are read from the shared chunks (then CA_DONE_zerop is created), Foldseek aligns the same hits with C-alpha (its own second stage and settings:
# the string scan before it is the same, so this is the full Foldseek search restricted to entries with coordinates), exact TM-align of every pooled pair (first 1,000 of all lists).
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; O=$W/e_review/nm/e36; E=$W/e_review/nm/e35; G=$W/scratch/af50; S=/dev/shm/zerop_master; L=/home/noahh/frontier_testbed/data/afdb50_large; F=$L/fsdb/afdb50; mkdir -p $O; export CUDA_VISIBLE_DEVICES="" TMPDIR=$G; rm -f $O/notes.txt; fail() { echo "$1" >> $O/notes.txt; exit 1; }
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; TH=40; sample=/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50
for i in $(seq 1 1500); do [ -e $E/E35_LISTS ] && break; sleep 60; done; [ -e $E/E35_LISTS ] || fail "no lists"
[ -s $G/hits.keys ] || nice -n 19 $P e35_af50.py lists $G $G/A/aln $G/B/aln > $O/lists.log 2>&1 || fail "lists"
if [ ! -s $G/sub.ok ]; then C=$(ls -d /dev/shm/foldfusion_master/afdb50_chunks) || fail "chunks gone"
  source $W/jobs/af50_chunks.sh; af50_stream | gzip -dc 2>/dev/null | nice -n 19 $W/phase3/big/zstream extract $G/hits.keys $F $G/sub_ca > $O/extract.json || fail "extract"; sort -n -k1,1 $G/sub_ca.index -o $G/sub_ca.index; cp ${sample}_ca.dbtype $G/sub_ca.dbtype
  [ $(wc -l < $G/sub_ca.index) = $(wc -l < $G/hits.keys) ] || fail "records missing"
  for x in "" _ss _h; do [ -s $F$x.dbtype ] || cp $sample$x.dbtype $G/sub$x.dbtype; $FG createsubdb $G/hits.keys $F$x $G/sub$x --subdb-mode 0 -v 1 || fail "subdb $x"; done
  # createsubdb links sub.lookup, sub_mapping and sub_taxonomy to the source database: remove the links BEFORE writing (2026-12-28: a write through this link emptied a shared lookup in the rehearsal)
  for x in .lookup _mapping _taxonomy .source; do [ -L $G/sub$x ] && rm $G/sub$x; done; [ -e $G/sub.lookup ] && fail "sub.lookup exists"; awk -F'\t' 'NR==FNR {k[$1]; next} $1 in k' $G/hits.keys $F.lookup > $G/sub.lookup; [ $(wc -l < $G/sub.lookup) = $(wc -l < $G/hits.keys) ] || fail "lookup incomplete"; echo ok > $G/sub.ok; touch $L/CA_DONE_zerop; fi
nice -n 19 $P e35_af50.py pref $G || fail "pref"
A="--sort-by-structure-bits 1 --alignment-type 2 --use-reverse-score 1 --sub-mat aa:3di.out,nucl:3di.out -a 1 --alignment-mode 3 -e inf --max-seq-len 65535 --comp-bias-corr 1 --comp-bias-corr-scale 0.5 --max-rejected 2147483647 --max-accept 2147483647 --gap-open aa:10,nucl:10 --gap-extend aa:1,nucl:1 --zdrop 40 -v 1"
for s in A B; do [ $s = A ] && q=$S/fs_scale/q || q=$S/p1hb/fq; for x in "afdb $G/sub" "scope $S/fs_scope/db"; do set -- $x; [ -s $G/ca.$s.$1.tsv ] && continue
  $FG tsv2db $G/pref.$s.$1.tsv $G/p.$s.$1 --output-dbtype 7 -v 1 && nice -n 19 $FG structurealign $q $2 $G/p.$s.$1 $G/a.$s.$1 $A --threads $TH && $FG convertalis $q $2 $G/a.$s.$1 $G/ca.$s.$1.tmp --format-output query,target,bits --threads $TH -v 1 && mv $G/ca.$s.$1.tmp $G/ca.$s.$1.tsv || fail "alignment with C-alpha $s $1"; rm -f $G/[pa].$s.$1 $G/[pa].$s.$1.*; done; done
nice -n 19 $P e35_af50.py merge $G || fail "merge"; nice -n 19 $P e35_af50.py eval $G $O/eval.json $TH > $O/eval.log 2>&1 || fail "eval"; grep -q 'counted false): 0$' $O/eval.log || echo "some pairs have no key, see eval.log" >> $O/notes.txt; cat $O/eval.log; cp $G/string.?.tsv $G/ca.?.tsv $O/; date -u +%FT%TZ > $O/E36_DONE
