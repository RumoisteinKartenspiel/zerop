#!/usr/bin/env python3
"""T039: rebuild the 19d_ctx train/val records at k=32 with backbone-coordinate noise.

Every geometry feature the 19d trunk reads is RECOMPUTED from the (perturbed) backbone:
  node[ 0:20]  feat_z   = (features20(bb_noisy, seg) - mu) / sd      [dualhead backbone_features]
  node[20:29]  dih9     = i4_features.dih9(N, CA, C)
  node[29:39]  f10      = Foldseek 3Di descriptor, numpy reimplementation (i22_tie_f10)
  node[39:43]  family A = i4_features.fam_A  (virtual side-chain probe occupancies)
  node[43:47]  family B = i4_features.fam_B  (Kabsch-Sander backbone H-bonds)
  node[47:53]  family C = i4_features.fam_C  (sin/cos phi, psi, omega)
  atoms        = N, CA, C, CB_virtual, O_old, O_new  (CB and both O rebuilt from perturbed N,CA,C)
  nbr          = K_NBR nearest virtual-CB neighbours OF THE PERTURBED STRUCTURE
Noise is isotropic Gaussian, sigma A per coordinate, applied independently to N, CA and C.

Targets (aa, mask, y8) are copied unchanged from the clean record: the model must predict the
TRUE sequence and the TRUE-structure Lorentz descriptor from a perturbed backbone.

Modes
  --validate         rebuild at sigma=0 and compare every node block against the cached
                     $ZEROP_MPNN_DATA/i7/full_chains.pkl records (k=16). Prints per-block max |diff|.
  --build            write the replica pickles used by scripts/i22_t039_train_k32_noise.py.

Options: --k=32 --sigmas=0.0,0.1,0.2 --reps=8 --limit=N --out=DIR --workers=N --seed=N
New SHA256-seeded replicas default to T039/data_sha256_v1. Historical data/ is
unchanged; an explicit --out must have matching recipe provenance to resume.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import sys, json, time, pickle, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, _P("LIB"))

import i4_features as F4
import i22_tie_f10 as TF
from backbone_features import features20

def _opt(name, default):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(name + "=")), default)

K_NBR = int(_opt("--k", "32"))
SIGMAS = [float(x) for x in _opt("--sigmas", "0.0,0.1,0.2").split(",")]
REPS = int(_opt("--reps", "8"))
LIMIT = int(_opt("--limit", "0"))
WORKERS = int(_opt("--workers", "16"))
SEED = int(_opt("--seed", "20391027"))
OUTD = Path(_opt("--out", (_P("MPNN_DATA") + "/queue_v2/T039/data_sha256_v1")))

BENCH = Path(os.environ.get("ZEROP_SCOPE_BENCH", _P("DATA_ROOT") + "/scope40_bench"))
GALLERY_DIR = Path((_P("DATA_ROOT") + "/dualhead_benchmark_20261023/pooling/gallery_cache"))
CACHE_PKL = Path((_P("DATA_ROOT") + "/dualhead_benchmark_20261023/training/data_cache.pkl"))
SPLIT_JSON = Path((_P("MPNN_DATA") + "/wtmpnn_full/split.json"))
FC_PKL = Path((_P("MPNN_DATA") + "/i7/full_chains.pkl"))

t0 = time.time()
def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- feature rebuild (worker side)
_SCALER = {}

def _init_worker(f_mu, f_sd, k):
    _SCALER["mu"] = f_mu
    _SCALER["sd"] = f_sd
    F4.K_NBR = k
    # i4_features.knn_cb(CB, k=K_NBR) bound its default at def time, so rebinding the module
    # global alone leaves it at 16. Rebind the default itself.
    F4.knn_cb.__defaults__ = (k,)
    assert F4.knn_cb.__defaults__ == (k,)

def f10_foldseek(bb):
    """Foldseek 3Di f10 for a backbone, single nearest virtual-centre partner (i22_tie_f10 method 'a').
    Rows 0 and L-1 have no u1/u2 and are copied from their in-range neighbour (they are never conv_safe)."""
    L = len(bb)
    out = np.zeros((L, 10), np.float32)
    if L < 4:
        return out
    _J, _dm, F = TF.cand_tables(np.asarray(bb, np.float64), kmax=1)
    out[1:L - 1] = F[:, 0].astype(np.float32)
    out[0] = out[1]
    out[L - 1] = out[L - 2]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

def rebuild_one(args):
    """(bb_clean (L,3,3), segments, sigma, seed) -> i4 record dict at the module K_NBR."""
    bb, seg, sigma, seed = args
    bb = np.asarray(bb, np.float64)
    if sigma > 0.0:
        bb = bb + np.random.default_rng(seed).normal(0.0, sigma, size=bb.shape)
    feat, _valid = features20(bb.astype(np.float32), np.asarray(seg))
    fz = np.nan_to_num((feat.astype(np.float32) - _SCALER["mu"]) / (_SCALER["sd"] + 1e-6),
                       nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    f10 = f10_foldseek(bb)
    return F4.build_record(bb, seg, fz, f10)

# ---------------------------------------------------------------- driver
def load_sources():
    split = json.loads(SPLIT_JSON.read_text())
    FC = pickle.loads(FC_PKL.read_bytes())
    need = set(split["train_leakfree"]) | set(split["val"])
    rows = {}
    for p in sorted(GALLERY_DIR.glob("part*.pkl")):
        for r in pickle.loads(p.read_bytes()):
            if r["sid"] in need and all(kk in r for kk in ("bb", "segments", "conv_safe")):
                rows[r["sid"]] = r
    scaler = pickle.loads(CACHE_PKL.read_bytes())["meta"]["scaler"]
    f_mu = scaler["mu"].astype(np.float32)
    f_sd = scaler["sd"].astype(np.float32)
    tr_ids = [s for s in split["train_leakfree"] if s in FC and s in rows and len(rows[s]["bb"]) == len(FC[s]["node"])]
    va_ids = [s for s in split["val"] if s in FC and s in rows and len(rows[s]["bb"]) == len(FC[s]["node"])]
    log(f"gallery rows {len(rows)}; usable train {len(tr_ids)} / val {len(va_ids)} "
        f"(cached FC train_leakfree {len([s for s in split['train_leakfree'] if s in FC])}, val {len([s for s in split['val'] if s in FC])})")
    return FC, rows, f_mu, f_sd, tr_ids, va_ids

BLOCKS = dict(feat_z=(0, 20), dih9=(20, 29), f10=(29, 39), famA=(39, 43), famB=(43, 47), famC=(47, 53))

def validate(FC, rows, f_mu, f_sd, ids):
    _init_worker(f_mu, f_sd, 16)          # k=16 so nbr is directly comparable to the cache
    diffs = {k: [] for k in BLOCKS}
    nbr_same, atom_d, n = [], [], 0
    for sid in ids:
        r = rows[sid]
        rec = rebuild_one((r["bb"], r["segments"], 0.0, 0))
        old = FC[sid]
        m = old["mask"]
        if not m.any():
            continue
        for k, (a, b) in BLOCKS.items():
            diffs[k].append(float(np.abs(rec["node"][m, a:b] - old["node"][m, a:b]).max()))
        nbr_same.append(float((rec["nbr"][m] == old["nbr"][m]).mean()))
        atom_d.append(float(np.abs(rec["atoms"][m] - old["atoms"][m]).max()))
        n += 1
    log(f"[validate] {n} chains rebuilt at sigma=0, k=16")
    for k in BLOCKS:
        v = np.array(diffs[k])
        log(f"[validate] node block {k:6s} cols {BLOCKS[k]}: max|diff| median={np.median(v):.6f} p95={np.quantile(v,0.95):.6f} max={v.max():.6f}")
    log(f"[validate] atoms max|diff| median={np.median(atom_d):.6f} max={max(atom_d):.6f}")
    log(f"[validate] nbr(k=16) identical fraction: mean={np.mean(nbr_same):.4f} min={min(nbr_same):.4f}")

def prepare_replica_cache(directory, recipe):
    """Reject legacy/foreign replicas before a partial build can mix seed schemes."""
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "manifest.json"
    if receipt.exists():
        if json.loads(receipt.read_text()) != recipe:
            raise ValueError(f"Replica recipe mismatch in {directory}; use a fresh --out directory")
    elif any(directory.glob("recs_*.pkl")):
        raise ValueError(f"Replica provenance missing in {directory}; use a fresh --out directory")
    else:
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(recipe, indent=2))
        temporary.replace(receipt)


def build(FC, rows, f_mu, f_sd, tr_ids, va_ids):
    OUTD.mkdir(parents=True, exist_ok=True)
    manifest = dict(k=K_NBR, sigmas=SIGMAS, reps=REPS, seed=SEED, n_train=len(tr_ids), n_val=len(va_ids),
                    seed_scheme="sid_sha256_v1",
                    ordered_ids_sha256=hashlib.sha256(json.dumps([tr_ids, va_ids]).encode()).hexdigest(),
                    scaler_sha256=hashlib.sha256(f_mu.tobytes() + f_sd.tobytes()).hexdigest())
    prepare_replica_cache(OUTD, manifest)
    for sigma in SIGMAS:
        nrep = 1 if sigma == 0.0 else REPS
        for rep in range(nrep):
            tag = f"sig{sigma:g}_rep{rep}_k{K_NBR}"
            out_p = OUTD / f"recs_{tag}.pkl"
            if out_p.exists():
                log(f"[build] {tag}: exists, skip")
                continue
            tasks, meta = [], []
            for split_name, ids in (("train", tr_ids), ("val", va_ids)):
                for i, sid in enumerate(ids):
                    r = rows[sid]
                    # one deterministic seed per (sid, sigma, rep)
                    s = (SEED * 1000003 + int.from_bytes(hashlib.sha256(sid.encode()).digest()[:8], "big") % 1000003 + rep * 7919 + int(sigma * 1000) * 104729) % (2**31 - 1)
                    tasks.append((r["bb"], r["segments"], sigma, s))
                    meta.append((split_name, sid))
            with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_worker,
                                     initargs=(f_mu, f_sd, K_NBR)) as ex:
                recs = list(ex.map(rebuild_one, tasks, chunksize=16))
            out = {"train": [], "val": []}
            for (split_name, sid), rec in zip(meta, recs):
                old = FC[sid]
                out[split_name].append(dict(rec, sid=sid, aa=old["aa"], mask=old["mask"], y8=old["y8"]))
            out_p.with_suffix(".tmp").write_bytes(pickle.dumps(out, protocol=4))
            out_p.with_suffix(".tmp").replace(out_p)
            log(f"[build] wrote {out_p} train={len(out['train'])} val={len(out['val'])}")
    (OUTD / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"[build] manifest {manifest}")

def main():
    FC, rows, f_mu, f_sd, tr_ids, va_ids = load_sources()
    if LIMIT:
        tr_ids, va_ids = tr_ids[:LIMIT], va_ids[:max(LIMIT // 10, 2)]
    if "--validate" in sys.argv:
        validate(FC, rows, f_mu, f_sd, (tr_ids + va_ids)[:int(_opt("--nval", "40"))])
    if "--build" in sys.argv:
        build(FC, rows, f_mu, f_sd, tr_ids, va_ids)
    log("DONE")

if __name__ == "__main__":
    main()
