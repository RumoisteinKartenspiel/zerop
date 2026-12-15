#!/usr/bin/env python3
"""zerop_fe: one command line for the frontier engine (phase 7 prototype).

  zerop_fe.py build FSDB OUTDIR [--w 0.5] [--csls-k 50]
      FSDB: a Foldseek DB prefix (needs FSDB, FSDB_ca, FSDB_h, FSDB_ss; e.g. `foldseek createdb` of PDB/mmCIF files,
      which also works on C-alpha-only input). Writes OUTDIR/store.* (compact lossless store), OUTDIR/db.* (0PDBv4
      search DB), OUTDIR/z3t.f16 (w * 3Di vector), OUTDIR/rt.f32 (hubness term), OUTDIR/build.json.
  zerop_fe.py search QUERY_FSDB OUTDIR HITS.tsv [--mode fast|default|sensitive] [--threads N]
      Builds the query DB and query vectors in a temporary directory, then runs zerop_fe_gpu.
      fast: shortlist 500; default: 1000; sensitive: 2000. Gate 35 (sqrt_minl), fast TM, CSLS a = 0.5.

Binaries and tables (override with environment variables): ZEROP_FE_GPU, ZEROP_COMPACT, ZEROP_Z3, ZEROP_PROJ,
ZC_NULL_TABLE, ZEROP_Z3_MODEL. The 3Di model is fitted once on SCOPe40 DEV folds and shipped.
Output TSV: query, target, score, lDDT, TM (score = Smith-Waterman score x sqrt(lDDT x TM); negative = not rescored),
and with --calibrate two more columns: P(true homolog) and the estimated FDR of the hit list cut at this hit
(isotonic model of score/sqrt(min length), fitted on SCOPe40 DEV folds; phase 6; ZEROP_CALIB overrides the model)."""
import argparse, shutil, json, os, subprocess, sys, tempfile, time
import numpy as np

W = "/home/noahh/frontier_testbed/zerop_master"
BIN = dict(fe=os.environ.get("ZEROP_FE_GPU", W + "/bin_fe/zerop_fe_gpu_v4"),
           fe5=os.environ.get("ZEROP_FE_GPU5", W + "/bin_fe/zerop_fe_gpu_v6"),
           zc=os.environ.get("ZEROP_COMPACT", W + "/bin_fe/zerop_compact_v1"),
           z3=os.environ.get("ZEROP_Z3", W + "/bin_fe/zerop_z3_v1"))
TAB = "/home/noahh/frontier_testbed/exp/gpu/compact/tables"
PROJ = os.environ.get("ZEROP_PROJ", TAB + "/tier0_proj.f32")
NULL = os.environ.get("ZC_NULL_TABLE", TAB + "/null_moments.f64")
WCCN = os.environ.get("ZEROP_WCCN", W + "/phase1/wccn_dev_l0.1.npz")
WCCN_TM = os.environ.get("ZEROP_WCCN_TM", W + "/phase1/wccn_tm_l0.1.npz")   # fitted on AFDB TM >= 0.5 pairs only (no SCOPe labels)
CALIB = os.environ.get("ZEROP_CALIB", W + "/phase6/calib2_k1000_sxcs_model.npz")
Z3M = os.environ.get("ZEROP_Z3_MODEL", W + "/phase1/z3model_dev.bin")
MODES = {"fast": 500, "default": 1000, "sensitive": 2000}
FLAGS = ["--cos-scale", "55", "--cos-shift", "-20", "--gap-open", "21", "--gap-extend", "2.1", "--csls", "0",
         "--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d", "--tm-fast1", "--gate-thresh", "35"]


def sh(cmd, threads):
    env = dict(os.environ, ZC_NULL_TABLE=NULL, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode:
        sys.exit(f"zerop_fe: command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stderr


def make_db(fsdb, out, threads):
    """compact store + full 0PDBv4 DB in Foldseek index order"""
    sh([BIN["zc"], "build", fsdb, PROJ, out + "/store"], threads)
    n = sum(1 for _ in open(fsdb + ".index"))
    ids = out + "/all_ids.txt"
    with open(ids, "w") as f: f.write("".join(f"{i}\n" for i in range(n)))
    sh([BIN["zc"], "expand", out + "/store", PROJ, ids, out + "/db"], threads)
    os.remove(ids)
    return n


def rt_term(t0, z3w, k, block=4096):
    """r_t: mean of the k largest similarities (t0.t0' + z3w.z3w'/w... folded) of every entry to the other entries"""
    X = np.hstack([t0, z3w]).astype(np.float32); n = len(X); rt = np.zeros(n, np.float32); k = min(k, n - 1)
    for i in range(0, n, block):
        S = X[i:i + block] @ X.T; S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = -np.inf
        rt[i:i + block] = np.partition(S, -k, axis=1)[:, -k:].mean(1)
    return rt


def wccn_apply(prefix, z3file, n, w, model=WCCN):
    """--metric wccn: replace tier0 by u[:512] and the 3Di block by u[512:], u = L2(M ([t0, sqrt(w) z3] - mu)),
    so that the engine's t0.t0 + x.x equals u.u (supervised metric fitted on SCOPe40 DEV; phase 1 follow-up).
    z3file holds w*z3 (target block) or z3 (query block); scale is detected from its norm."""
    m = np.load(model)
    t0 = np.fromfile(prefix + ".tier0_fp16", np.float16).reshape(n, 512).astype(np.float32)
    t0 /= np.maximum(np.linalg.norm(t0, axis=1, keepdims=True), 1e-9)
    z = np.fromfile(z3file, np.float16).reshape(n, -1).astype(np.float32)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    u = (np.hstack([t0, np.sqrt(w) * z]) - m["mu"]) @ m["M"]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    os.replace(prefix + ".tier0_fp16", prefix + ".tier0_orig_fp16")
    shutil.copyfile(z3file, z3file + ".orig")  # original z3 block, used by the final-z3 rescoring (final_z3_rescore)
    u[:, :512].astype(np.float16).tofile(prefix + ".tier0_fp16"); u[:, 512:].astype(np.float16).tofile(z3file)
    return u


def build(a):
    os.makedirs(a.outdir, exist_ok=True); t = time.time()
    n = make_db(a.fsdb, a.outdir, a.threads)
    sh([BIN["z3"], Z3M, a.fsdb + "_ss", a.outdir + "/z3t.f16", "--w", str(a.w)], a.threads)
    if a.metric in ("wccn", "wccn-tm"):
        u = wccn_apply(a.outdir + "/db", a.outdir + "/z3t.f16", n, a.w, WCCN if a.metric == "wccn" else WCCN_TM)
        rt_term(u[:, :512], u[:, 512:], a.csls_k).tofile(a.outdir + "/rt.f32")
    else:
        t0 = np.fromfile(a.outdir + "/db.tier0_fp16", np.float16).reshape(n, 512).astype(np.float32)
        t0 /= np.maximum(np.linalg.norm(t0, axis=1, keepdims=True), 1e-9)
        z = np.fromfile(a.outdir + "/z3t.f16", np.float16).reshape(n, -1).astype(np.float32)
        # s1 = t0.t0 + w z3.z3 = [t0, sqrt(w) z3] . [t0, sqrt(w) z3]; the stored target block is w z3
        rt_term(t0, z / np.sqrt(a.w), a.csls_k).tofile(a.outdir + "/rt.f32")
    json.dump(dict(fsdb=a.fsdb, n=n, w=a.w, csls_k=a.csls_k, metric=a.metric, z3_model=Z3M, proj=PROJ, secs=round(time.time() - t, 1)),
              open(a.outdir + "/build.json", "w"), indent=1)
    print(f"zerop_fe build: {n} entries in {time.time() - t:.1f} s -> {a.outdir}")


def fsdb_lengths(fsdb):
    """name -> length from a Foldseek DB (headers in FSDB_h, lengths from FSDB_ss.index: size - 2)"""
    L = {int(l.split()[0]): int(l.split()[2]) - 2 for l in open(fsdb + "_ss.index")}
    out = {}
    for l in open(fsdb + "_h.index"):
        k, off, sz = map(int, l.split())
        out[k] = (off, sz)
    with open(fsdb + "_h", "rb") as f:
        hb = f.read()
    return {hb[o:o + n].split(b"\0")[0].decode().split()[0]: L[k] for k, (o, n) in out.items() if k in L}


def calibrate(hits, qlen, tlen, model=CALIB):
    """append P(true) and estimated FDR (pooled over all hits, as in phase 6) to a hit TSV, in place"""
    m = np.load(model); rows = [l.rstrip("\n").split("\t") for l in open(hits)]
    s = np.array([float(r[2]) for r in rows])
    ml = np.array([min(qlen.get(r[0], 0), tlen.get(r[1], 0)) for r in rows], float)
    z = np.where((s > 0) & (ml > 0), s / np.sqrt(np.maximum(ml, 1)), -np.inf)
    p = np.where(np.isfinite(z), np.interp(z, m["x"], m["y"]), 0.0)
    o = np.argsort(-z, kind="stable"); fdr = np.empty_like(p)
    fdr[o] = np.cumsum(1 - p[o]) / np.arange(1, len(p) + 1)
    fdr[~np.isfinite(z)] = 1.0
    tmp = hits + ".tmp"
    with open(tmp, "w") as f:
        for r, pi, fi in zip(rows, p, fdr): f.write("\t".join(r) + f"\t{pi:.4f}\t{fi:.4f}\n")
    os.replace(tmp, hits)


def search(a):
    meta = json.load(open(a.outdir + "/build.json"))
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        t = time.time()
        nq = make_db(a.query_fsdb, tmp, a.threads)
        sh([BIN["z3"], Z3M, a.query_fsdb + "_ss", tmp + "/z3q.f16"], a.threads)
        if meta.get("metric") in ("wccn", "wccn-tm"): wccn_apply(tmp + "/db", tmp + "/z3q.f16", nq, meta["w"], WCCN if meta["metric"] == "wccn" else WCCN_TM)
        tq = time.time() - t
        K = MODES[a.mode]
        cmd = [BIN["fe5" if a.final_z3 else "fe"], "search", tmp + "/db", a.outdir + "/db", a.hits, "--topk", str(K), "--max-out", str(min(K, 1000))] + FLAGS + \
              ["--s1-extra", a.outdir + "/z3t.f16", tmp + "/z3q.f16", "--s1-bias", a.outdir + "/rt.f32", "--s1-bias-w", "0.5"]
        if a.final_z3:
            cmd += ["--final-z3", str(a.final_z3)]
            if meta.get("metric") in ("wccn", "wccn-tm"):   # Stage-1 blocks are WCCN-transformed: the final term uses the original z3 vectors
                cmd += ["--final-z3-vecs", a.outdir + "/z3t.f16.orig", tmp + "/z3q.f16.orig"]
        if a.timing_json: cmd += ["--timing-json", a.timing_json]
        t2 = time.time(); sh(cmd, a.threads); ts = time.time() - t2
    if a.calibrate:
        calibrate(a.hits, fsdb_lengths(a.query_fsdb), fsdb_lengths(meta["fsdb"]))
    print(f"zerop_fe search: query preparation {tq:.1f} s, search {ts:.1f} s ({a.mode}, K={K}) -> {a.hits}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build"); b.add_argument("fsdb"); b.add_argument("outdir"); b.add_argument("--w", type=float, default=0.5)
    b.add_argument("--csls-k", type=int, default=50); b.add_argument("--threads", type=int, default=16)
    b.add_argument("--metric", choices=["sum", "wccn", "wccn-tm"], default="wccn", help="Stage-1 space: summed vector, DEV-fitted WCCN metric, or WCCN fitted on AFDB structure pairs only")
    q = s.add_parser("search"); q.add_argument("query_fsdb"); q.add_argument("outdir"); q.add_argument("hits")
    q.add_argument("--mode", choices=list(MODES), default="default"); q.add_argument("--threads", type=int, default=16)
    q.add_argument("--timing-json", default="")
    q.add_argument("--final-z3", type=float, default=1.0,
                   help="phase 4c: final score x exp(C w cos(z3)), engine v6; default 1.0 (chosen on DEV, confirmed in the engine); 0 = off")
    q.add_argument("--calibrate", action="store_true", help="append P(true) and estimated FDR columns")
    a = p.parse_args()
    build(a) if a.cmd == "build" else search(a)
