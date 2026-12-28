#!/bin/bash
# TIMEOUT: 20000
# NOSTEAL
# E30b (2026-12-28): second batch of finished intermediates on the RAM disk (not read since 19-24 Dec): zstd in place, every file tested before the original is removed. Restore: zstd -d --rm FILE.zst
O=/home/noahh/frontier_testbed/zerop_master/e_review/nm/e30; cd /dev/shm/zerop_master || exit 1; echo "b before $(du -s --block-size=1G . | cut -f1) GB $(date -Is)" >> $O/shm.txt
{ find lz p8s_500000 -type f -size +50M; ls p1hb/fs/fs_exhinf_B.tsv fs_scope/fsgpu_maxall_einf_scope.tsv fs_scope/fs_einf_aa.tsv v2/v2_cath_all_diag.tsv v2/v2_scope_cpu_r1.tsv v2/v2_scope_gput0_r1.tsv; find h_cath/runs h_cath/kq_all -type f -name '*.tsv' -size +200M; find h_codec/afdb -name enc.coords.bin; } 2>/dev/null | grep -v '\.zst$' | sort -u > $O/files_b.txt
xargs -a $O/files_b.txt -P 6 -I{} nice -n 19 bash -c 'f="$1"; fuser -s "$f" && exit 0; zstd -q -6 -T3 "$f" -o "$f.zst" && zstd -tq "$f.zst" && rm -f "$f"' _ {}
echo "b after $(du -s --block-size=1G . | cut -f1) GB $(date -Is)" >> $O/shm.txt; date -u +%FT%TZ > $O/E30b_DONE
