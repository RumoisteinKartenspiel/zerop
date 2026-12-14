"""Five-mode SCOPe40 all-vs-all comparison: stock zerop (CPU, CUDA), compact store (CPU, CUDA), Foldseek.

usage: run_bench.py PREP_DIR PDB_DIR WORK_DIR SCRATCH_DIR

PREP_DIR comes from prepare_scope40.py. SCRATCH_DIR holds the temporary candidate DBs of the compact
modes (use a RAM disk such as /dev/shm/...). Binaries come from $ZEROP_BIN (sw_fast_0p_mmap,
sw_fast_0p_gpu, zerop_compact) and $FOLDSEEK; tables from $ZC_TABLES (export_compact_tables.py).
Every mode searches all domains against all domains with self hits excluded.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TOPK = 1000
ZEROP_FLAGS = ["--cos-scale", "55.0", "--cos-shift", "-20.0", "--gap-open", "21.0", "--gap-extend", "2.1",
               "--csls", "0.0", "--aa-weight", "1.4", "--rev", "--comp-bias", "--rescore3d"]


def run(cmd, log, env=None):
    t = time.time()
    with open(log, "a") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n"); f.flush()
        subprocess.run(list(map(str, cmd)), check=True, stdout=f, stderr=f, env=env)
    return time.time() - t


def dir_bytes(files):
    return sum(os.path.getsize(f) for f in files)


def read_zerop_hits(path):
    hits = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or p[0] in ("query", "#query"):
                continue
            q, t = p[0].removesuffix(".pdb"), p[1].removesuffix(".pdb")
            if q != t:   # zerop excludes self hits by default; keep the scoring independent of that
                hits.setdefault(q, []).append((t, float(p[2])))
    return hits


def read_foldseek_hits(path):
    hits = {}
    with open(path) as f:
        for line in f:
            q, t, bits = line.split("\t")[:3]
            q, t = q.removesuffix(".pdb"), t.removesuffix(".pdb")
            if q != t:
                hits.setdefault(q, []).append((t, float(bits)))
    return hits


# ---------------------------------------------------------------- evaluation (Foldseek / paper protocol)
def evaluate(hits, lab, names, rng_seed=1):
    """ROC1/ROC5 per level (Family, Superfamily, Fold; TP = same level but not the finer one, FP = other
    fold, the rest ignored) and pooled sensitivity at FDR 1/5/10% (TP = same superfamily, FP = other fold)."""
    fam = {n: lab[n] for n in names}
    sf = {n: ".".join(lab[n].split(".")[:3]) for n in names}
    fold = {n: ".".join(lab[n].split(".")[:2]) for n in names}
    from collections import Counter
    cf, cs, cfo = Counter(fam.values()), Counter(sf.values()), Counter(fold.values())
    levels = ("family", "superfamily", "fold")
    roc = {lv: {"roc1": [], "roc5": []} for lv in levels}
    pooled = []
    for q in names:
        npos = {"family": cf[fam[q]] - 1, "superfamily": cs[sf[q]] - cf[fam[q]], "fold": cfo[fold[q]] - cs[sf[q]]}
        ranked = sorted(hits.get(q, []), key=lambda x: -x[1])
        for lv in levels:
            if npos[lv] == 0:
                continue
            tp, fp, at = 0, 0, []
            for t, s in ranked:
                if fold[t] != fold[q]:
                    fp += 1; at.append(tp)
                    if fp == 5:
                        break
                elif (lv == "family" and fam[t] == fam[q]) or (lv == "superfamily" and sf[t] == sf[q] and fam[t] != fam[q]) \
                        or (lv == "fold" and sf[t] != sf[q]):
                    tp += 1
            at += [tp] * (5 - len(at))
            roc[lv]["roc1"].append(at[0] / npos[lv]); roc[lv]["roc5"].append(np.mean(at) / npos[lv])
        for t, s in ranked:
            if sf[t] == sf[q]:
                pooled.append((s, 1))
            elif fold[t] != fold[q]:
                pooled.append((s, 0))
    rng = np.random.default_rng(rng_seed)
    out = {}
    for lv in levels:
        r5 = np.array(roc[lv]["roc5"]); boot = [r5[rng.integers(0, len(r5), len(r5))].mean() for _ in range(1000)]
        out[lv] = {"n_queries": len(r5), "roc1": float(np.mean(roc[lv]["roc1"])), "roc5": float(r5.mean()),
                   "roc5_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    total_pos = sum(cs[sf[q]] - 1 for q in names)
    pooled.sort(key=lambda x: -x[0]); lab_ = np.array([p[1] for p in pooled]); sc = np.array([p[0] for p in pooled])
    tp = np.cumsum(lab_); fp = np.cumsum(1 - lab_)
    last = np.r_[sc[1:] != sc[:-1], True]            # evaluate only at score thresholds (ties kept together)
    tp, fp = tp[last], fp[last]; fdr = fp / np.maximum(tp + fp, 1)
    for a in (0.01, 0.05, 0.10):
        ok = fdr <= a
        out[f"sens_at_fdr{int(a * 100)}"] = float(tp[ok].max() / total_pos) if ok.any() else 0.0
    return out


def agreement(ref, other):
    a = {(q, t): s for q, v in ref.items() for t, s in v}; b = {(q, t): s for q, v in other.items() for t, s in v}
    common = a.keys() & b.keys()
    return {"hits_ref": len(a), "hits": len(b), "shared": len(common), "identical_scores": sum(a[k] == b[k] for k in common),
            "only_ref": len(a.keys() - b.keys()), "only_this": len(b.keys() - a.keys())}


def main():
    prep, pdb_dir, work, scratch = map(Path, sys.argv[1:5])
    work.mkdir(parents=True, exist_ok=True); scratch.mkdir(parents=True, exist_ok=True)
    zbin = Path(os.environ["ZEROP_BIN"]); fs = os.environ["FOLDSEEK"]; tables = Path(os.environ["ZC_TABLES"])
    threads = os.environ.get("OMP_NUM_THREADS", "16")
    env = dict(os.environ, ZC_NULL_TABLE=str(tables / "null_moments.f64"))
    log = work / "commands.log"; log.write_text("")
    names = prep.joinpath("domains.txt").read_text().split()
    lab = dict(l.split() for l in prep.joinpath("lookup.tsv").read_text().splitlines())
    db = prep / "db" / "scope40"
    nres = int(np.fromfile(str(db) + ".aa", np.uint8).size)
    R = {"n_domains": len(names), "n_residues": nres, "modes": {}}
    proj = tables / "tier0_proj.f32"; store = work / "compact" / "scope40"; store.parent.mkdir(exist_ok=True)
    zc = zbin / "zerop_compact"

    # ---- builds (timed) and on-disk sizes
    stock_files = [str(db) + e for e in (".meta", ".feat_u8", ".rscale_f32", ".aa", ".ca", ".tier0_fp16")]
    t_cbuild = run([zc, "build", prep / "set.coords.bin", proj, store, "--seg", prep / "set.seg.bin"], log, env)
    t_cbuild_gpu = run([zc, "build", prep / "set.coords.bin", proj, work / "compact" / "scope40_gpubuild", "--seg", prep / "set.seg.bin", "--gpu"], log, env)
    comp_files = [str(store) + e for e in (".zf", ".zoff", ".zdict", ".zmod", ".sq8", ".sq8p", ".sq8x")]
    fsdir = work / "foldseek"; fsdir.mkdir(exist_ok=True)
    t_fbuild = run([fs, "createdb", pdb_dir, fsdir / "db", "--threads", threads], log)
    fs_files = [str(p) for p in fsdir.iterdir() if p.name.startswith("db")]
    sizes = {"zerop_0PDBv4": dir_bytes(stock_files), "compact": dir_bytes(comp_files), "foldseek": dir_bytes(fs_files)}

    # ---- A: stock zerop CPU
    out = {}
    t = run([zbin / "sw_fast_0p_mmap", "search", db, db, work / "A.tsv", "--topk", TOPK, "--max-out", TOPK, "--threads", threads] + ZEROP_FLAGS, log)
    out["A_zerop_cpu"] = dict(search_s=t, db_bytes=sizes["zerop_0PDBv4"], tsv=work / "A.tsv")
    # ---- B: stock zerop CUDA
    t = run([zbin / "sw_fast_0p_gpu", "search", db, db, work / "B.tsv", "--topk", TOPK, "--max-out", TOPK] + ZEROP_FLAGS, log)
    out["B_zerop_cuda"] = dict(search_s=t, db_bytes=sizes["zerop_0PDBv4"], tsv=work / "B.tsv")
    # ---- C/D: compact store -> candidate DB (RAM disk) -> stock engine
    qvec = prep / "set.tier0.bin"
    for key, gpu, engine in (("C_compact_cpu", [], ["sw_fast_0p_mmap"]), ("D_compact_cuda", ["--gpu"], ["sw_fast_0p_gpu"])):
        ids, mini = work / f"{key}.ids.bin", scratch / f"{key}_mini"
        t1 = run([zc, "stage1", store, qvec, ids, "--n", TOPK, "--exact"] + gpu, log, env)
        t2 = run([zc, "expand", store, proj, ids, mini] + gpu, log, env)
        extra = ["--threads", threads] if not gpu else []
        t3 = run([zbin / engine[0], "search", db, mini, work / f"{key}.tsv", "--topk", TOPK, "--max-out", TOPK] + extra + ZEROP_FLAGS, log)
        pool = (ids.stat().st_size / 4 - len(names)) / len(names)   # per query: uint32 count + ids
        out[key] = dict(search_s=t1 + t2 + t3, stage1_s=t1, expand_s=t2, align_s=t3, mean_pool=float(pool),
                        db_bytes=sizes["compact"], tsv=work / f"{key}.tsv")
        for p in scratch.glob(f"{key}_mini*"):
            p.unlink()
    # ---- E: Foldseek (3Di+AA, prefilter, -e 10, up to 1000 hits per query)
    t1 = run([fs, "search", fsdir / "db", fsdir / "db", fsdir / "aln", work / "fs_tmp", "--threads", threads, "-e", "10", "--max-seqs", TOPK], log)
    t2 = run([fs, "convertalis", fsdir / "db", fsdir / "db", fsdir / "aln", work / "E.tsv", "--format-output", "query,target,bits", "--threads", threads], log)
    out["E_foldseek"] = dict(search_s=t1 + t2, db_bytes=sizes["foldseek"], tsv=work / "E.tsv")

    # ---- scoring
    ref = read_zerop_hits(work / "A.tsv")
    for key, m in out.items():
        hits = read_foldseek_hits(m["tsv"]) if key.startswith("E") else read_zerop_hits(m["tsv"])
        m.update(evaluate(hits, lab, names))
        if not key.startswith(("A", "E")):
            m["agreement_vs_A"] = agreement(ref, hits)
        m["ms_per_query"] = 1000 * m["search_s"] / len(names)
        m["bytes_per_residue"] = m["db_bytes"] / nres
        m["tsv"] = str(m["tsv"])
    R["modes"] = out
    R["builds_s"] = {"compact_cpu": t_cbuild, "compact_gpu": t_cbuild_gpu, "foldseek": t_fbuild}
    (work / "results.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
