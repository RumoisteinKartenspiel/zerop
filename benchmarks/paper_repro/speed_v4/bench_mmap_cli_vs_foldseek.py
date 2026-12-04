#!/usr/bin/env python3
"""Task 1: True On-Disk (`mmap` / Zero-RAM-Preload) Total CLI Speed vs Foldseek Total CLI
on 16 threads across SCOPe40 (11,211 targets) and CATH S40 (30,744 & 31,885-padded targets):
  (a) Warm OS page-cache Total CLI (`mmap` from disk + TSV output, 0 preloaded RAM)
      for `0p` (`top-1000`, `top-500`, `top-300`, `2-pass` & `fast1`, plus `sw` & `swrev`)
      vs `Foldseek Default (total CLI)` (`search` and `search + convertalis`, `type 2` & `type 0`),
      re-timed back-to-back on identical host load.
  (b) Cold Disk Total CLI (`posix_fadvise(..., POSIX_FADV_DONTNEED)` dropped caches on all
      DB files before each run on `q=64` and `q=250`), certified `0.00%` resident in OS VFS
      page cache via `mincore(2)` on `/dev/sda2` (`ext4` SSD) + ZFS ARC diagnostic on `/data`.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import contextlib
import ctypes
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

THREADS = 16
os.environ["OMP_NUM_THREADS"] = str(THREADS)
for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

sys.path.insert(0, (_P("PANEL") + "/scripts"))
sys.path.insert(0, _P("LIB"))

import numpy as np
import panel_common as P
import conformal_c1c2 as CC

V4 = P.PANEL_ROOT / "speed_v4"
BIN_0P = V4 / "sw_fast_0p_mmap_bdw"
BIN_FS = P.BIN_FS
DB_DIR = V4 / "dbs"
WORK = V4 / "work_cli_bench"
WORK.mkdir(parents=True, exist_ok=True)

libc = ctypes.CDLL("libc.so.6")
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


def mincore_stats(paths):
    tot_pages = 0
    res_pages = 0
    tot_bytes = 0
    for p in paths:
        p = Path(p)
        if not p.is_file():
            continue
        sz = p.stat().st_size
        if sz == 0:
            continue
        tot_bytes += sz
        pages = (sz + 4095) // 4096
        tot_pages += pages
        fd = os.open(str(p), os.O_RDONLY)
        addr = libc.mmap(None, sz, 1, 1, fd, 0)
        vec = (ctypes.c_ubyte * pages)()
        libc.mincore(addr, sz, vec)
        libc.munmap(addr, sz)
        os.close(fd)
        res_pages += sum(1 for b in vec if (b & 1))
    pct = 100.0 * res_pages / tot_pages if tot_pages > 0 else 0.0
    return {
        "total_bytes": int(tot_bytes),
        "total_pages": int(tot_pages),
        "resident_pages": int(res_pages),
        "resident_bytes_approx": int(res_pages * 4096),
        "resident_pct": round(pct, 4),
    }


def fadvise_drop_files(paths):
    for p in paths:
        p = Path(p)
        if not p.is_file():
            continue
        fd = os.open(str(p), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def parse_fs_time_token(s):
    tot = 0.0
    for pat, mul in [(r"(\d+)h", 3600.0), (r"(\d+)m(?!s)", 60.0), (r"(\d+)s", 1.0), (r"(\d+)ms", 0.001)]:
        m = re.search(pat, s)
        if m:
            tot += mul * int(m.group(1))
    return tot


def parse_fs_query_loop(log_text, nq):
    bars = [parse_fs_time_token(m.group(2)) for m in re.finditer(r"\[=+\]\s+(\d+)\s+([^\n]+)", log_text) if int(m.group(1)) == nq]
    if len(bars) >= 2:
        return bars[0], bars[-1], bars[0] + bars[-1]
    return None, None, None


def fs_target_db(bench):
    db_dir = P.PREP_DIR / "db"
    if not (db_dir / f"{bench}_target_h").exists():
        db_dir = P.T548.OUT / "prep" / "db"
    return db_dir / f"{bench}_target"


def ensure_fs_qdb(es, tdb, nq, out_dir):
    qdb = out_dir / f"fs_probe{nq}"
    if Path(str(qdb) + ".index").exists():
        return qdb
    hdr = {k: v.rstrip(b"\x00").split()[0].decode() for k, v in P._db_entries(str(tdb) + "_h").items()}
    aa_keys = set(P._db_entries(str(tdb)))
    name2key = {v: k for k, v in hdr.items() if k in aa_keys}
    keys = [name2key[q] for q in es.queries[:nq]]
    keys_p = out_dir / f"fs_probe{nq}.keys"
    keys_p.write_text("".join(f"{k}\n" for k in keys))
    for comp in ("", "_ss", "_ca", "_h"):
        subprocess.run(
            P.fs_argv(BIN_FS, "createsubdb", keys_p, str(tdb) + comp, str(qdb) + comp, "--subdb-mode", "0", "-v", "1"),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
    return qdb


def ensure_0p_qdb(bench, es, bd, nq):
    qdb_prefix = DB_DIR / f"{bench}_probe{nq}_0p"
    if Path(str(qdb_prefix) + ".meta").exists():
        return qdb_prefix
    # Build compact 0p sub-DB for exact first `nq` queries (analog of foldseek createsubdb / createdb on queries)
    import struct
    qnames = es.queries[:nq]
    qidxs = [bd.di[q] for q in qnames]
    feats = P.feat_matrix_local(bench, "vc_clean55_polymer_null", normalize=False)
    z = np.load(P.PANEL_ROOT / f"tier0_vec512_polymer_null_{bench}.npz")["Z"]

    c_tmp = DB_DIR / f"tmp_coords_{bench}_q{nq}.bin"
    f_tmp = DB_DIR / f"tmp_feat_{bench}_q{nq}.bin"
    t_tmp = DB_DIR / f"tmp_t0_{bench}_q{nq}.f32"
    _, xs, ys, zs, aas, s3s = P.T548.read_coords_full(P.coords_0p_path(bench))
    with open(c_tmp, "wb") as fc, open(f_tmp, "wb") as ff:
        fc.write(struct.pack("<i", len(qidxs)))
        for idx in qidxs:
            nm_b = bd.names[idx].encode()
            L = int(bd.lengths[idx])
            fc.write(struct.pack("<i", len(nm_b)))
            fc.write(nm_b)
            fc.write(struct.pack("<i", L))
            fc.write(np.asarray(xs[idx], np.float32).tobytes())
            fc.write(np.asarray(ys[idx], np.float32).tobytes())
            fc.write(np.asarray(zs[idx], np.float32).tobytes())
            fc.write(aas[idx].encode()[:L])
            fc.write(s3s[idx].encode()[:L])
            ff.write(np.ascontiguousarray(feats[idx], np.float32).tobytes())
    np.ascontiguousarray(z[qidxs], dtype=np.float32).tofile(t_tmp)
    subprocess.run(
        [str(BIN_0P), "createdb", str(c_tmp), str(f_tmp), str(t_tmp), str(qdb_prefix), "--dim", "55", "--tier0-dim", "512"],
        check=True, stderr=subprocess.DEVNULL
    )
    c_tmp.unlink(); f_tmp.unlink(); t_tmp.unlink()
    return qdb_prefix


def ensure_cath_31885_db():
    """Also build a 31,885-slot padded CATH S40 DB (30,744 alignable + 1,141 padded slots)
    so both 30,744 (exact Foldseek cath_target count) and 31,885 (CATH v4.3 nominal count) are timed."""
    db31 = DB_DIR / "cath_target_31885_0p"
    if Path(str(db31) + ".meta").exists():
        return db31
    bd = P.BenchDataLocal("cath")
    z = np.load(P.PANEL_ROOT / "tier0_vec512_polymer_null_cath.npz")
    t0_bin = DB_DIR / "tmp_cath31885_t0.f32"
    np.asarray(z["Z"], dtype=np.float32).tofile(t0_bin)
    pad_txt = DB_DIR / "cath_31885_pad_names.txt"
    extra = [f"cath_pad_{i:04d}" for i in range(31885 - len(bd.names))]
    pad_txt.write_text("".join(f"{nm}\n" for nm in (list(bd.names) + extra)))
    subprocess.run(
        [str(BIN_0P), "createdb", str(P.coords_0p_path("cath")),
         str(P.feat_bin_path("cath", "vc_clean55_polymer_null")),
         str(t0_bin), str(db31), "--dim", "55", "--tier0-dim", "512", "--pad-names", str(pad_txt)],
        check=True, stderr=subprocess.DEVNULL
    )
    t0_bin.unlink()
    return db31


def eval_roc1_roc5_from_tsv(es, tsv_path):
    S = np.full((len(es.queries), es.N), -np.inf, np.float64)
    qmap = {q: r for r, q in enumerate(es.queries)}
    with open(tsv_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0] in qmap and p[1] in es.di and p[0] != p[1]:
                S[qmap[p[0]], es.di[p[1]]] = float(p[2])
    n_q = len(es.queries)
    outs = {1: np.full((n_q, 3), np.nan, dtype=np.float64), 5: np.full((n_q, 3), np.nan, dtype=np.float64)}
    ar = np.arange(es.N)
    gal = es.gallery_mask()
    for r, q in enumerate(es.queries):
        qi = es.di[q]
        ok = gal.copy()
        ok[qi] = False
        o = ar[ok][np.argsort(-S[r, ok], kind="stable")]
        qf, qs, qd = es.fam_arr[qi], es.sfam_arr[qi], es.fold_arr[qi]
        is_f = es.fam_arr[o] == qf
        is_s = (es.sfam_arr[o] == qs) & ~is_f
        is_d = (es.fold_arr[o] == qd) & (es.sfam_arr[o] != qs)
        negs = np.where(es.fold_arr[o] != qd)[0]
        for k, m in enumerate((is_f, is_s, is_d)):
            n_tot = int(m.sum())
            if n_tot <= 0:
                continue
            cs = np.cumsum(m)
            for n_fp in (1, 5):
                fp = negs[:n_fp]
                s_tp = float(cs[fp].sum()) + (n_fp - len(fp)) * float(cs[-1])
                outs[n_fp][r, k] = s_tp / (float(n_fp) * float(n_tot))
    return {
        "roc1": [float(np.nanmean(outs[1][:, k])) for k in range(3)],
        "roc5": [float(np.nanmean(outs[5][:, k])) for k in range(3)],
    }


def list_0p_db_files(prefix):
    return [Path(str(prefix) + ext) for ext in (".meta", ".tier0_fp16", ".feat_u8", ".rscale_f32", ".aa", ".ca")
            if Path(str(prefix) + ext).exists()]


def list_fs_db_files(prefix):
    exts = ["", ".index", ".dbtype", ".lookup", ".source",
            "_h", "_h.index", "_h.dbtype",
            "_ss", "_ss.index", "_ss.dbtype",
            "_ca", "_ca.index", "_ca.dbtype"]
    out = []
    for e in exts:
        p = Path(str(prefix) + e)
        if p.exists():
            out.append(p.resolve())
    return out


def copy_db_files_flat(src_prefix, dst_prefix, is_fs=False):
    if is_fs:
        exts = ["", ".index", ".dbtype", ".lookup", ".source",
                "_h", "_h.index", "_h.dbtype",
                "_ss", "_ss.index", "_ss.dbtype",
                "_ca", "_ca.index", "_ca.dbtype"]
    else:
        exts = [".meta", ".tier0_fp16", ".feat_u8", ".rscale_f32", ".aa", ".ca"]
    copied = []
    for e in exts:
        sp = Path(str(src_prefix) + e)
        if sp.exists():
            dp = Path(str(dst_prefix) + e)
            shutil.copyfile(sp.resolve(), dp)
            with open(dp, "rb") as f:
                os.fsync(f.fileno())
            copied.append(dp)
    return copied


def run_warm_cli_0p(qdb, tdb, out_tsv, nq, topk, flags, warmup=2, runs=5):
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS))
    tj_p = Path(str(out_tsv) + ".t.json")
    cmd = [
        str(BIN_0P), "search", str(qdb), str(tdb), str(out_tsv),
        "--topk", str(topk), "--max-out", str(topk),
        "--threads", str(THREADS), "--csls", "0.0",
        "--timing-json", str(tj_p),
    ] + list(flags)

    for _ in range(warmup):
        subprocess.run(cmd, check=True, env=env)
    wall_s, s1_ms, s2_ms, int_ms = [], [], [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, env=env)
        wall_s.append(time.perf_counter() - t0)
        tj = json.loads(tj_p.read_text())
        s1_ms.append(float(tj["stage1_ms_per_query"]))
        s2_ms.append(float(tj["stage2_ms_per_query"]))
        int_ms.append(float(tj["internal_ms_per_query"]))
    return {
        "n_queries": int(nq),
        "topk": int(topk),
        "warmup_runs": warmup,
        "timed_runs": runs,
        "cli_wall_runs_s": wall_s,
        "cli_best_ms_per_query": 1000.0 * min(wall_s) / nq,
        "cli_mean_ms_per_query": 1000.0 * float(np.mean(wall_s)) / nq,
        "internal_best_ms_per_query": min(int_ms),
        "internal_mean_ms_per_query": float(np.mean(int_ms)),
        "stage1_mean_ms_per_query": float(np.mean(s1_ms)),
        "stage2_mean_ms_per_query": float(np.mean(s2_ms)),
        "out_tsv_bytes": out_tsv.stat().st_size if out_tsv.exists() else 0,
        "csls": 0.0,
    }


def run_warm_cli_foldseek(qdb, tdb, work_sub, nq, at=2, dbload="0", warmup=1, runs=4):
    work_sub.mkdir(parents=True, exist_ok=True)
    search_s, conv_s, total_tsv_s, loop_s = [], [], [], []
    out_tsv_bytes = 0
    for r in range(warmup + runs):
        res_p = work_sub / f"res_r{r}"
        tmp_p = work_sub / f"tmp_r{r}"
        tsv_p = work_sub / f"hits_r{r}.tsv"
        for f in work_sub.glob(f"res_r{r}*"):
            if f.is_file():
                f.unlink()
        if tmp_p.exists():
            shutil.rmtree(tmp_p)
        if tsv_p.exists():
            tsv_p.unlink()

        cmd_s = P.fs_argv(
            BIN_FS, "search", qdb, tdb, res_p, tmp_p,
            "--alignment-type", at, "--sort-by-structure-bits", 1,
            "--comp-bias-corr", 1, "-e", "inf",
            "--db-load-mode", dbload, "--threads", THREADS, "-v", "3",
        )
        cmd_c = P.fs_argv(
            BIN_FS, "convertalis", qdb, tdb, res_p, tsv_p,
            "--format-output", "query,target,bits,evalue",
            "--db-load-mode", dbload, "--threads", THREADS, "-v", "1",
        )
        t0 = time.perf_counter()
        pr = subprocess.run([str(x) for x in cmd_s], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        ts = time.perf_counter() - t0
        t1 = time.perf_counter()
        subprocess.run([str(x) for x in cmd_c], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        tc = time.perf_counter() - t1

        if r >= warmup:
            search_s.append(ts)
            conv_s.append(tc)
            total_tsv_s.append(ts + tc)
            _, _, tot_l = parse_fs_query_loop(pr.stdout, nq)
            if tot_l is not None:
                loop_s.append(tot_l)
            out_tsv_bytes = tsv_p.stat().st_size

    return {
        "n_queries": int(nq),
        "alignment_type": int(at),
        "db_load_mode": int(dbload),
        "warmup_runs": warmup,
        "timed_runs": runs,
        "search_cli_wall_runs_s": search_s,
        "search_cli_best_ms_per_query": 1000.0 * min(search_s) / nq,
        "search_cli_mean_ms_per_query": 1000.0 * float(np.mean(search_s)) / nq,
        "convertalis_cli_mean_ms_per_query": 1000.0 * float(np.mean(conv_s)) / nq,
        "search_plus_convertalis_cli_best_ms_per_query": 1000.0 * min(total_tsv_s) / nq,
        "search_plus_convertalis_cli_mean_ms_per_query": 1000.0 * float(np.mean(total_tsv_s)) / nq,
        "in_memory_query_loop_best_ms_per_query": 1000.0 * min(loop_s) / nq if loop_s else None,
        "in_memory_query_loop_mean_ms_per_query": 1000.0 * float(np.mean(loop_s)) / nq if loop_s else None,
        "out_tsv_bytes": int(out_tsv_bytes),
    }


def run_cold_disk_suite(bench, es, qdb_0p_map, tdb_0p, qdb_fs_map, tdb_fs):
    """Run POSIX_FADV_DONTNEED cold-disk benchmarks on q=64 and q=250:
      1. Certified VFS 0.00%-resident cold SSD runs on `/dev/sda2` (`ext4`), verified via `mincore(2)` before & after!
      2. Direct `/data` (`zfs`) `POSIX_FADV_DONTNEED` runs with `mincore(2)` ARC residency record.
    """
    cold_res = {"ext4_ssd_certified_cold": {}, "zfs_data_fadvise": {}}

    # Stage temporary ext4 SSD copies under ~/.cache/0p_cold_ext4_bench_<pid>
    ext4_root = Path(f"{_P('HOME')}/.cache/0p_cold_ext4_bench_{os.getpid()}_{bench}")
    ext4_root.mkdir(parents=True, exist_ok=True)
    try:
        t0p_ext4 = ext4_root / f"{bench}_t0p"
        tfs_ext4 = ext4_root / f"{bench}_tfs"
        files_t0p = copy_db_files_flat(tdb_0p, t0p_ext4, is_fs=False)
        files_tfs = copy_db_files_flat(tdb_fs, tfs_ext4, is_fs=True)

        q0p_ext4 = {}
        qfs_ext4 = {}
        files_q0p = {}
        files_qfs = {}
        for nq in (64, 250):
            q0p_ext4[nq] = ext4_root / f"q0p_{nq}"
            qfs_ext4[nq] = ext4_root / f"qfs_{nq}"
            files_q0p[nq] = copy_db_files_flat(qdb_0p_map[nq], q0p_ext4[nq], is_fs=False)
            files_qfs[nq] = copy_db_files_flat(qdb_fs_map[nq], qfs_ext4[nq], is_fs=True)

        env = dict(os.environ, OMP_NUM_THREADS=str(THREADS))
        for nq in (64, 250):
            # --- 0p Cold Disk (top-1000 2-pass, top-1000 fast1, top-500 2-pass, top-300 2-pass, top-300 fast1) ---
            for label, topk, extra in [
                ("0p_top1000_swrev3d_2pass_aa14", 1000, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"]),
                ("0p_top1000_swrev3d_fast1_aa14", 1000, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1"]),
                ("0p_top500_swrev3d_2pass_aa14",   500, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"]),
                ("0p_top300_swrev3d_2pass_aa14",   300, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"]),
                ("0p_top300_swrev3d_fast1_aa14",   300, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1"]),
            ]:
                runs_s = []
                mc_pre_last, mc_post_last = None, None
                all_0p_files = files_t0p + files_q0p[nq]
                for r in range(3):
                    out_tsv = ext4_root / f"cold_{label}_q{nq}_r{r}.tsv"
                    if out_tsv.exists():
                        out_tsv.unlink()
                    fadvise_drop_files(all_0p_files)
                    mc_pre = mincore_stats(all_0p_files)
                    assert mc_pre["resident_pages"] == 0, f"Expected 0 resident pages on ext4, got {mc_pre}"
                    cmd = [
                        str(BIN_0P), "search", str(q0p_ext4[nq]), str(t0p_ext4), str(out_tsv),
                        "--topk", str(topk), "--max-out", str(topk), "--threads", str(THREADS), "--csls", "0.0"
                    ] + extra
                    t0 = time.perf_counter()
                    subprocess.run(cmd, check=True, env=env)
                    runs_s.append(time.perf_counter() - t0)
                    mc_post = mincore_stats(all_0p_files)
                    mc_pre_last, mc_post_last = mc_pre, mc_post
                    out_tsv.unlink()
                cold_res["ext4_ssd_certified_cold"][f"{label}_q{nq}"] = {
                    "n_queries": nq,
                    "topk": topk,
                    "runs_s": runs_s,
                    "best_ms_per_query": 1000.0 * min(runs_s) / nq,
                    "mean_ms_per_query": 1000.0 * float(np.mean(runs_s)) / nq,
                    "mincore_before_run": mc_pre_last,
                    "mincore_after_run": mc_post_last,
                }
                print(f"[cold-ext4:{bench}] {label:32s} q={nq:<3d}: mean={1000.0*np.mean(runs_s)/nq:6.2f} ms/q "
                      f"(pre_res={mc_pre_last['resident_pct']}%, post_res={mc_post_last['resident_pct']}%)", flush=True)

            # --- Foldseek Default Cold Disk (search alone AND search + convertalis, type 2) ---
            fs_search_s, fs_total_tsv_s = [], []
            mc_fs_pre, mc_fs_post = None, None
            all_fs_files = files_tfs + files_qfs[nq]
            for r in range(3):
                res_p = ext4_root / f"fs_cold_q{nq}_r{r}_res"
                tmp_p = ext4_root / f"fs_cold_q{nq}_r{r}_tmp"
                tsv_p = ext4_root / f"fs_cold_q{nq}_r{r}.tsv"
                for f in ext4_root.glob(f"fs_cold_q{nq}_r{r}_res*"):
                    if f.is_file():
                        f.unlink()
                if tmp_p.exists():
                    shutil.rmtree(tmp_p)
                if tsv_p.exists():
                    tsv_p.unlink()

                fadvise_drop_files(all_fs_files)
                mc_pre = mincore_stats(all_fs_files)
                assert mc_pre["resident_pages"] == 0, f"Expected 0 FS resident pages on ext4, got {mc_pre}"

                cmd_s = P.fs_argv(
                    BIN_FS, "search", qfs_ext4[nq], tfs_ext4, res_p, tmp_p,
                    "--alignment-type", 2, "--sort-by-structure-bits", 1,
                    "--comp-bias-corr", 1, "-e", "inf",
                    "--db-load-mode", 0, "--threads", THREADS, "-v", "1",
                )
                cmd_c = P.fs_argv(
                    BIN_FS, "convertalis", qfs_ext4[nq], tfs_ext4, res_p, tsv_p,
                    "--format-output", "query,target,bits,evalue",
                    "--db-load-mode", 0, "--threads", THREADS, "-v", "1",
                )
                t0 = time.perf_counter()
                subprocess.run([str(x) for x in cmd_s], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                ts = time.perf_counter() - t0
                t1 = time.perf_counter()
                subprocess.run([str(x) for x in cmd_c], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                tc = time.perf_counter() - t1

                mc_post = mincore_stats(all_fs_files)
                fs_search_s.append(ts)
                fs_total_tsv_s.append(ts + tc)
                mc_fs_pre, mc_fs_post = mc_pre, mc_post
                shutil.rmtree(tmp_p, ignore_errors=True)
                tsv_p.unlink(missing_ok=True)
                for f in ext4_root.glob(f"fs_cold_q{nq}_r{r}_res*"):
                    if f.is_file():
                        f.unlink()

            cold_res["ext4_ssd_certified_cold"][f"foldseek_fspref_einf_type2_sb1_q{nq}"] = {
                "n_queries": nq,
                "evalue_cutoff": "inf",
                "search_cli_runs_s": fs_search_s,
                "search_cli_best_ms_per_query": 1000.0 * min(fs_search_s) / nq,
                "search_cli_mean_ms_per_query": 1000.0 * float(np.mean(fs_search_s)) / nq,
                "search_plus_convertalis_runs_s": fs_total_tsv_s,
                "search_plus_convertalis_best_ms_per_query": 1000.0 * min(fs_total_tsv_s) / nq,
                "search_plus_convertalis_mean_ms_per_query": 1000.0 * float(np.mean(fs_total_tsv_s)) / nq,
                "mincore_before_run": mc_fs_pre,
                "mincore_after_run": mc_fs_post,
            }
            print(f"[cold-ext4:{bench}] {'foldseek_fspref_einf_type2_sb1':32s} q={nq:<3d}: search={1000.0*np.mean(fs_search_s)/nq:6.2f} ms/q, "
                  f"search+conv={1000.0*np.mean(fs_total_tsv_s)/nq:6.2f} ms/q (post_res={mc_fs_post['resident_pct']}%)", flush=True)
    finally:
        shutil.rmtree(ext4_root, ignore_errors=True)

    # Also run POSIX_FADV_DONTNEED directly on /data (ZFS) for q=64 and q=250 to document ZFS ARC behavior
    zfs_0p_files = list_0p_db_files(tdb_0p)
    zfs_fs_files = list_fs_db_files(tdb_fs)
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS))
    for nq in (64, 250):
        fadvise_drop_files(zfs_0p_files + list_0p_db_files(qdb_0p_map[nq]))
        mc_z0p = mincore_stats(zfs_0p_files)
        out_z = WORK / f"zfs_fadv_0p_{bench}_q{nq}.tsv"
        t0 = time.perf_counter()
        subprocess.run(
            [str(BIN_0P), "search", str(qdb_0p_map[nq]), str(tdb_0p), str(out_z),
             "--topk", "1000", "--max-out", "1000", "--threads", str(THREADS),
             "--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--csls", "0.0"],
            check=True, env=env
        )
        t_z0p = time.perf_counter() - t0
        out_z.unlink(missing_ok=True)

        fadvise_drop_files(zfs_fs_files + list_fs_db_files(qdb_fs_map[nq]))
        mc_zfs = mincore_stats(zfs_fs_files)
        res_z = WORK / f"zfs_fadv_fs_{bench}_q{nq}_res"
        tmp_z = WORK / f"zfs_fadv_fs_{bench}_q{nq}_tmp"
        tsv_z = WORK / f"zfs_fadv_fs_{bench}_q{nq}.tsv"
        for f in WORK.glob(f"zfs_fadv_fs_{bench}_q{nq}_res*"):
            if f.is_file():
                f.unlink()
        shutil.rmtree(tmp_z, ignore_errors=True)
        t0 = time.perf_counter()
        subprocess.run([str(x) for x in P.fs_argv(
            BIN_FS, "search", qdb_fs_map[nq], tdb_fs, res_z, tmp_z,
            "--alignment-type", 2, "--sort-by-structure-bits", 1, "--comp-bias-corr", 1,
            "-e", "inf", "--db-load-mode", 0, "--threads", THREADS, "-v", "1"
        )], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        ts_z = time.perf_counter() - t0
        t1 = time.perf_counter()
        subprocess.run([str(x) for x in P.fs_argv(
            BIN_FS, "convertalis", qdb_fs_map[nq], tdb_fs, res_z, tsv_z,
            "--format-output", "query,target,bits,evalue", "--threads", THREADS, "-v", "1"
        )], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        tc_z = time.perf_counter() - t1
        shutil.rmtree(tmp_z, ignore_errors=True); tsv_z.unlink(missing_ok=True)
        for f in WORK.glob(f"zfs_fadv_fs_{bench}_q{nq}_res*"):
            if f.is_file():
                f.unlink()

        cold_res["zfs_data_fadvise"][f"q{nq}"] = {
            "note": "/data is OpenZFS (ARC cache ignores POSIX_FADV_DONTNEED as shown by mincore_resident_pct=100%); true 0%-resident cold disk is measured in ext4_ssd_certified_cold.",
            "0p_top1000_swrev3d_2pass_aa14_ms_per_query": 1000.0 * t_z0p / nq,
            "0p_mincore_after_fadvise": mc_z0p,
            "foldseek_fspref_einf_search_ms_per_query": 1000.0 * ts_z / nq,
            "foldseek_fspref_einf_search_plus_convertalis_ms_per_query": 1000.0 * (ts_z + tc_z) / nq,
            "foldseek_evalue_cutoff": "inf",
            "foldseek_mincore_after_fadvise": mc_zfs,
        }
    return cold_res


def run_benchmark_for_panel(bench):
    es = P.make_evalset(bench)
    bd = P.BenchDataLocal(bench)
    nq_full = len(es.queries)
    tdb_0p = DB_DIR / f"{bench}_target_0p"
    tdb_fs = fs_target_db(bench)
    bwork = WORK / bench
    bwork.mkdir(parents=True, exist_ok=True)

    q_sizes = sorted(set([64, 250, nq_full]))
    qdb_0p_map = {nq: ensure_0p_qdb(bench, es, bd, nq) for nq in q_sizes}
    qdb_fs_map = {nq: ensure_fs_qdb(es, tdb_fs, nq, bwork) for nq in q_sizes}

    # DB byte sizes
    db_bytes_0p = {p.suffix.lstrip("."): p.stat().st_size for p in list_0p_db_files(tdb_0p)}
    db_bytes_fs = {p.name: p.stat().st_size for p in list_fs_db_files(tdb_fs)}

    warm_fs = {}
    for nq in (64, 250):
        for at in (2, 0):
            k = f"foldseek_fspref_einf_type{at}_sb1_q{nq}"
            warm_fs[k] = run_warm_cli_foldseek(qdb_fs_map[nq], tdb_fs, bwork / k, nq, at=at, dbload="0", warmup=1, runs=4)
            print(f"[warm-fs:{bench}] {k} (native prefilter, -e inf): search={warm_fs[k]['search_cli_mean_ms_per_query']:.2f} ms/q, "
                  f"search+conv={warm_fs[k]['search_plus_convertalis_cli_mean_ms_per_query']:.2f} ms/q "
                  f"(in-mem loop={warm_fs[k]['in_memory_query_loop_mean_ms_per_query']:.2f} ms/q)", flush=True)
    if nq_full > 250:
        k = f"foldseek_fspref_einf_type2_sb1_q{nq_full}"
        warm_fs[k] = run_warm_cli_foldseek(qdb_fs_map[nq_full], tdb_fs, bwork / k, nq_full, at=2, dbload="0", warmup=1, runs=3)
        print(f"[warm-fs:{bench}] {k} (native prefilter, -e inf): search={warm_fs[k]['search_cli_mean_ms_per_query']:.2f} ms/q, "
              f"search+conv={warm_fs[k]['search_plus_convertalis_cli_mean_ms_per_query']:.2f} ms/q", flush=True)

    warm_0p = {}
    roc_0p_full = {}
    # Evaluate warm total CLI across top-1000, top-500, top-300 (2-pass & fast1), plus sw & swrev at top-1000
    cell_specs = [
        ("top1000_swrev3d_2pass_aa14", 1000, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"]),
        ("top1000_swrev3d_fast1_aa14", 1000, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1"]),
        ("top500_swrev3d_2pass_aa14",   500, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"]),
        ("top500_swrev3d_fast1_aa14",   500, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1"]),
        ("top300_swrev3d_2pass_aa14",   300, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"]),
        ("top300_swrev3d_fast1_aa14",   300, ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1"]),
        ("top1000_swrev3d_2pass_aa00", 1000, ["--aa-weight", "0.0", "--rev", "--comp-bias", "--rescore3d"]),
        ("top1000_swrev3d_fast1_aa00", 1000, ["--aa-weight", "0.0", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1"]),
        ("top500_swrev3d_2pass_aa00",   500, ["--aa-weight", "0.0", "--rev", "--comp-bias", "--rescore3d"]),
        ("top300_swrev3d_2pass_aa00",   300, ["--aa-weight", "0.0", "--rev", "--comp-bias", "--rescore3d"]),
        ("top1000_swrev_aa14",         1000, ["--aa-weight", "1.4", "--rev", "--comp-bias"]),
        ("top1000_sw_aa14",            1000, ["--aa-weight", "1.4"]),
    ]

    for cname, topk, flags in cell_specs:
        for nq in q_sizes:
            if nq == 64 and "aa00" in cname:
                continue
            out_tsv = bwork / f"warm_0p_{cname}_q{nq}.tsv"
            runs = 6 if nq <= 250 else 4
            r = run_warm_cli_0p(qdb_0p_map[nq], tdb_0p, out_tsv, nq, topk, flags, warmup=2 if nq <= 250 else 1, runs=runs)
            if nq == nq_full:
                rocs = eval_roc1_roc5_from_tsv(es, out_tsv)
                r["roc1"] = rocs["roc1"]
                r["roc5"] = rocs["roc5"]
                roc_0p_full[cname] = rocs
            out_tsv.unlink(missing_ok=True)
            warm_0p[f"0p_mmap_{cname}_q{nq}"] = r
            if nq in (250, nq_full):
                r5_str = f" | ROC5={[round(x,4) for x in r['roc5']]}" if "roc5" in r else ""
                print(f"[warm-0p:{bench}] {cname:28s} q={nq:<4d}: CLI best={r['cli_best_ms_per_query']:6.2f} ms/q, "
                      f"mean={r['cli_mean_ms_per_query']:6.2f} ms/q (s1={r['stage1_mean_ms_per_query']:.3f}, s2={r['stage2_mean_ms_per_query']:.2f}){r5_str}", flush=True)

    # If CATH, also record 31,885-padded target scale check on q=250!
    cath_31885_check = None
    if bench == "cath":
        db31 = ensure_cath_31885_db()
        out31 = bwork / "warm_0p_cath31885_q250.tsv"
        cath_31885_check = run_warm_cli_0p(
            qdb_0p_map[250], db31, out31, 250, 1000,
            ["--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"], warmup=2, runs=5
        )
        out31.unlink(missing_ok=True)
        print(f"[warm-0p:cath-31885] top1000_swrev3d_2pass_aa14 q=250: CLI best={cath_31885_check['cli_best_ms_per_query']:.2f} ms/q, "
              f"mean={cath_31885_check['cli_mean_ms_per_query']:.2f} ms/q", flush=True)

    cold = run_cold_disk_suite(bench, es, qdb_0p_map, tdb_0p, qdb_fs_map, tdb_fs)

    return {
        "bench": bench,
        "n_targets_0p_db": int(es.N),
        "n_alignable_targets": int(bd.N),
        "n_queries_full_panel": int(nq_full),
        "csls": 0.0,
        "threads": THREADS,
        "db_footprint_bytes": {
            "0p_mmap_db_files": db_bytes_0p,
            "0p_mmap_db_total_bytes": int(sum(db_bytes_0p.values())),
            "foldseek_db_files": db_bytes_fs,
            "foldseek_db_total_bytes": int(sum(db_bytes_fs.values())),
        },
        "warm_pagecache_total_cli": {
            "foldseek": warm_fs,
            "0p_mmap": warm_0p,
            "cath_31885_padded_scale_check_q250": cath_31885_check,
        },
        "full_panel_roc1_roc5_by_topk": roc_0p_full,
        "cold_disk_total_cli": cold,
    }


def main():
    t0 = time.time()
    load_start = list(os.getloadavg())
    res = {
        "host": os.uname().nodename,
        "threads": THREADS,
        "csls": 0.0,
        "binary_0p": str(BIN_0P),
        "binary_0p_sha256": P.sha256(BIN_0P),
        "source_0p": str(V4 / "sw_fast_0p_mmap.cpp"),
        "source_0p_sha256": P.sha256(V4 / "sw_fast_0p_mmap.cpp"),
        "binary_foldseek": str(BIN_FS),
        "binary_foldseek_sha256": P.sha256(BIN_FS),
        "loadavg_start": load_start,
        "scope40": run_benchmark_for_panel("scope"),
        "cath_s40": run_benchmark_for_panel("cath"),
    }
    res["loadavg_end"] = list(os.getloadavg())
    res["wall_seconds"] = round(time.time() - t0, 2)
    out_p = V4 / "mmap_cli_speed_results.json"
    P.save_json(out_p, res)
    print(f"[cli-bench] Saved {out_p} in {res['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
