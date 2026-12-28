#!/bin/bash
# TIMEOUT: 20000
# NOSTEAL
# E30d (2026-12-28): Foldseek test databases of 15-18 Dec on disk (scratch/fsg_5000000, and the 0.5, 1, 2, 5 M parts of scratch/nm_e5; no result lists) compressed in place, tested before the original is removed. Restore: zstd -d --rm FILE.zst
O=/home/noahh/frontier_testbed/zerop_master/e_review/nm/e30; cd /home/noahh/frontier_testbed/zerop_master/scratch || exit 1; echo "disk d before $(du -sm fsg_5000000 nm_e5 | cut -f1 | paste -sd+ | bc) MB $(date -Is)" >> $O/shm.txt
find fsg_5000000 nm_e5 -type f -size +50M ! -name "*.zst" ! -name "*.tsv" ! -name "mpad_all*" | sort > $O/files_d.txt
xargs -a $O/files_d.txt -P 2 -I{} nice -n 19 bash -c 'f="$1"; fuser -s "$f" && exit 0; zstd -q -6 -T3 "$f" -o "$f.zst" && zstd -tq "$f.zst" && rm -f "$f"' _ {}
echo "disk d after $(du -sm fsg_5000000 nm_e5 | cut -f1 | paste -sd+ | bc) MB $(date -Is)" >> $O/shm.txt; date -u +%FT%TZ > $O/E30d_DONE
