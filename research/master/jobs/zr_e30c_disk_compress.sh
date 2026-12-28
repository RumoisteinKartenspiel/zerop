#!/bin/bash
# TIMEOUT: 20000
# NOSTEAL
# E30c (2026-12-28): two Foldseek test databases of 15-16 Dec on disk (scratch/fs5Ml, scratch/fsg_500000) compressed in place, tested before the original is removed. Restore: zstd -d --rm FILE.zst
O=/home/noahh/frontier_testbed/zerop_master/e_review/nm/e30; cd /home/noahh/frontier_testbed/zerop_master/scratch || exit 1; echo "disk c before $(du -sm fs5Ml fsg_500000 | cut -f1 | paste -sd+ | bc) MB $(date -Is)" >> $O/shm.txt
find fs5Ml fsg_500000 -type f -size +50M ! -name '*.zst' | sort > $O/files_c.txt
xargs -a $O/files_c.txt -P 2 -I{} nice -n 19 bash -c 'f="$1"; fuser -s "$f" && exit 0; zstd -q -6 -T3 "$f" -o "$f.zst" && zstd -tq "$f.zst" && rm -f "$f"' _ {}
echo "disk c after $(du -sm fs5Ml fsg_500000 | cut -f1 | paste -sd+ | bc) MB $(date -Is)" >> $O/shm.txt; date -u +%FT%TZ > $O/E30c_DONE
