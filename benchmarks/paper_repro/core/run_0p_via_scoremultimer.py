#!/usr/bin/env python3
"""T365 apples-to-apples: feed 0p chain alignments through Foldseek-Multimer's own C++ assembler.

Arms (all scored by foldseek `scoremultimer` + `createmultimerreport`, complex score = max over
assignments of 0.5*(qTM+tTM), exactly as fsmm_avgTM / t365_mm_eval.load_matrix):
  A1  fsmm_default     3Di k-mer prefilter -> expandmultimer -> structurealign 3Di+AA -> scoremultimer
                       (rerun from scratch; report byte-identical to T365 mm_at2_report)
  A2  fs_exhaustive    ALL 512x512 chain pairs -> the identical stage-2 structurealign command -> scoremultimer
  A3  0p_m1_aaXX       0p vc_clean55_polymer_null swrev3d alignments (the exact --dump-aln residue pairs
                       quat_tm used), 1 per chain pair -> scoremultimer
  A4  0p_m4_aaXX       0p top-4 alternative-register alignments per chain pair -> PATCHED scoremultimer
                       (stock keeps only the first line per chain pair; see report)
Extra controls:
  A3p 0p_m1_aaXX restricted to the complex pairs that survived FSMM's 3Di prefilter
  A2q FS exhaustive 3Di+AA alignments -> quat_tm.py single-frame assembler (2x2 aligner x assembler)
  quatS/quatH 0p -> quat_tm.py (recomputed from the cached dumps, parity-checked vs the equalized JSON)
All 0p alignments use csls = 0.0.
"""
import os as _zp_os, sys as _zp_sys  # paper_repro path shim (see _paths.py)
_zp_root = _zp_os.path.dirname(_zp_os.path.dirname(_zp_os.path.abspath(__file__)))
_zp_sys.path[:0] = [_zp_root] + [_zp_os.path.join(_zp_root, _d) for _d in sorted(_zp_os.listdir(_zp_root))
                    if _zp_os.path.isdir(_zp_os.path.join(_zp_root, _d)) and not _d.startswith(('_', '.'))]
from _paths import P as _P  # noqa: E402
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import hashlib
import inspect
import json
import multiprocessing as mp
import pickle
import re
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(_P("PANEL"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_t365_equalized as EQ  # noqa: E402  (make_rel, boot, fin, hungarian_all, _worker, quat_tm)

T365 = EQ.T365
MM0P = EQ.MM0P
QT = EQ.QT
M = EQ.M
WORK = ROOT / "multimer_3dcomplex" / "work" / "t365_scoremultimer"
FS = Path((_P("FOLDSEEK") + "/build/src/foldseek"))
FS_PATCHED = WORK / "fs_patched" / "build" / "src" / "foldseek"
TOPM_BIN = WORK / "src" / "sw_topm_t548_bdw"
PANEL = T365 / "cplx" / "panel"
ORIG_TMP = T365 / "tmp" / "mm_at2" / "11546892295640481780"
ORIG_MMTMP = ORIG_TMP / "multimersearch_tmp" / "16864479349587862009"
QUERY = ORIG_TMP / "query"            # the exact query DB easy-multimersearch built in T365
OUT_JSON = ROOT / "results" / "multimer_t365_0p_scoremultimer.json"
THREADS = "16"
VER = "v2"                            # v1 0p DBs used 1-based dump pairs (off by one) and are not reported
LEVELS = EQ.LEVELS
PROV = {}

# exact stage-2 / scoremultimer / report parameter strings, copied from the -v 3 log of the
# from-scratch easy-multimersearch rerun (WORK/arm1/run.log lines 188/193/205)
SA_PAR = ("--tmscore-threshold 0 --tmscore-threshold-mode 0 --lddt-threshold 0 --sort-by-structure-bits 1 "
          "--alignment-type 2 --exact-tmscore 0 --sub-mat aa:3di.out,nucl:3di.out -a 1 --alignment-mode 0 "
          "--alignment-output-mode 0 --wrapped-scoring 0 -e 10000 --min-seq-id 0 --min-aln-len 0 --seq-id-mode 0 "
          "--alt-ali 0 -c 0 --cov-mode 0 --max-seq-len 65535 --comp-bias-corr 1 --comp-bias-corr-scale 1 "
          "--max-rejected 2147483647 --max-accept 2147483647 --add-self-matches 0 --db-load-mode 0 "
          "--pca substitution:1.100,context:1.400 --pcb substitution:4.100,context:5.800 --score-bias 0 --realign 0 "
          "--realign-score-bias -0.2 --realign-max-seqs 2147483647 --corr-score-weight 0 --gap-open aa:10,nucl:10 "
          "--gap-extend aa:1,nucl:1 --zdrop 40 --compressed 0 -v 3")
SM_PAR = ("--min-assigned-chains-ratio 0 --monomer-include-mode 0 -v 3 -c 0 --cov-mode 0 "
          "--interface-lddt-threshold 0 --chain-tm-threshold 0 --multimer-tm-threshold 0 --min-aligned-chains 2")
REP_PAR = "--db-output 0 -v 3"


def sha(p):
    p = Path(p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    PROV[str(p)] = h.hexdigest()
    return PROV[str(p)]


def sh(cmd, log):
    t0 = time.monotonic()
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}\n")
        f.flush()
        subprocess.run(cmd, shell=True, check=True, stdout=f, stderr=subprocess.STDOUT)
    return time.monotonic() - t0


# ----------------------------------------------------------------------------- MMseqs DB I/O
def read_db(base):
    """{key: bytes-without-trailing-NUL}; handles DBWriter split data files base.0..base.N."""
    base = str(base)
    if os.path.exists(base):
        parts = [base]
    else:
        parts = sorted((p for p in Path(base).parent.glob(Path(base).name + ".*")
                        if re.fullmatch(r"\d+", p.suffix[1:] or "x")), key=lambda p: int(p.suffix[1:]))
    blob = b"".join(open(p, "rb").read() for p in parts)
    out = {}
    for line in open(base + ".index"):
        k, o, n = line.split()
        o, n = int(o), int(n)
        assert blob[o + n - 1] == 0, f"bad entry {base} {k}"
        out[int(k)] = blob[o:o + n - 1]
    return out


def write_db(base, entries, dbtype):
    base = str(base)
    off = 0
    with open(base, "wb") as fd, open(base + ".index", "w") as fi:
        for k in sorted(entries):
            b = entries[k] + b"\0"
            fd.write(b)
            fi.write(f"{k}\t{off}\t{len(b)}\n")
            off += len(b)
    with open(base + ".dbtype", "wb") as f:
        f.write(np.int32(dbtype).tobytes())


def panel_maps():
    key_of, name_of = {}, {}
    for line in open(str(PANEL) + ".lookup"):
        k, nm, _ = line.split("\t")
        key_of[nm] = int(k)
        name_of[int(k)] = nm
    seq = {k: v.rstrip(b"\n").decode() for k, v in read_db(PANEL).items()}
    return key_of, name_of, seq


def fs_name(n0p):
    return n0p.replace("__", "_")


# ----------------------------------------------------------------------------- CIGAR helpers
def cigar_from_pairs(P):
    """P (n,2) 0-based strictly increasing pairs -> compressed MMseqs CIGAR (I=query, D=target)."""
    out, run = [], 1
    for k in range(1, len(P)):
        di, dj = P[k, 0] - P[k - 1, 0] - 1, P[k, 1] - P[k - 1, 1] - 1
        if di == 0 and dj == 0:
            run += 1
            continue
        out.append(f"{run}M")
        if di:
            out.append(f"{di}I")
        if dj:
            out.append(f"{dj}D")
        run = 1
    out.append(f"{run}M")
    return "".join(out)


def pairs_from_cigar(qs, ts, cig):
    P, i, j = [], qs, ts
    for n, c in re.findall(r"(\d*)([MID])", cig):
        n = int(n) if n else 1
        if c == "M":
            P.extend((i + x, j + x) for x in range(n))
            i += n
            j += n
        elif c == "I":
            i += n
        else:
            j += n
    return np.array(P, np.int64).reshape(-1, 2)


def aln_line(tkey, score, P, qL, tL, qseq, tseq):
    ident = sum(qseq[a] == tseq[b] for a, b in P) / max(len(P), 1)
    return (f"{tkey}\t{int(round(score))}\t{ident:.3f}\t0.000E+00\t{P[0, 0]}\t{P[-1, 0]}\t{qL}\t"
            f"{P[0, 1]}\t{P[-1, 1]}\t{tL}\t{cigar_from_pairs(P)}")


# ----------------------------------------------------------------------------- build alignment DBs
def build_0p_dbs(tag, key_of, seq):
    """A3 (dump, 1/pair) and A4 (top-4, hit order) alignment DBs + hit-1 parity vs the dump."""
    dump = EQ.WORK / f"aln_swrev3d_vc_clean55_polymer_null_{tag}.tsv"
    topm = WORK / "topm" / f"topm_polymer_null_{tag}.tsv"
    sha(dump), sha(topm)
    d1, d4 = WORK / f"db_0p_m1_{tag}_{VER}", WORK / f"db_0p_m4_{tag}_{VER}"
    stats = {}
    dumped = {}
    with open(dump) as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 14 or not p[13]:
                continue
            # the --dump-aln 'pairs' column is 0-based (Kabsch RMSD of 0-based pairs == ca_rmsd column
            # to 5e-5 A; eval_t365_equalized.py's `ix - 1` is an off-by-one, see report)
            P = EQ._parse_pairs(p[13]).astype(np.int64)
            dumped[(p[0], p[1])] = (float(p[4]), P)
    # round-trip + start sanity on the dump
    rt_bad = sum(1 for (q, t), (_, P) in list(dumped.items())[::97]
                 if not np.array_equal(pairs_from_cigar(P[0, 0], P[0, 1], cigar_from_pairs(P)), P))
    stats["dump_pairs_nonempty"] = len(dumped)
    stats["cigar_roundtrip_failures_sampled"] = rt_bad
    alt = defaultdict(list)
    par_same = par_diff = par_missing = 0
    with open(topm) as f:
        for line in f:
            q, t, h, sc, qs, qe, ts, te, nm, cig = line.rstrip("\n").split("\t")
            P = pairs_from_cigar(int(qs), int(ts), cig)
            assert len(P) == int(nm)
            if h == "1":
                ref = dumped.get((q, t))
                if ref is None:
                    par_missing += 1
                elif np.array_equal(ref[1], P):
                    par_same += 1
                else:
                    par_diff += 1
            alt[(q, t)].append((int(h), float(sc), P))
    stats["hit1_parity"] = dict(identical=par_same, different=par_diff, not_in_dump=par_missing)
    nh = np.array([len(v) for v in alt.values()])
    stats["topm_hits_per_pair"] = {str(k): int((nh == k).sum()) for k in range(1, 5)}
    for out, src in ((d1, "dump"), (d4, "topm")):
        if Path(str(out) + ".dbtype").exists():
            continue
        ent = defaultdict(list)
        if src == "dump":
            for (q, t), (sc, P) in dumped.items():
                qk, tk = key_of[fs_name(q)], key_of[fs_name(t)]
                ent[qk].append((tk, 0, aln_line(tk, 1000 * sc, P, len(seq[qk]), len(seq[tk]), seq[qk], seq[tk])))
        else:
            for (q, t), hits in alt.items():
                qk, tk = key_of[fs_name(q)], key_of[fs_name(t)]
                for h, sc, P in hits:
                    ent[qk].append((tk, h, aln_line(tk, sc, P, len(seq[qk]), len(seq[tk]), seq[qk], seq[tk])))
        data = {}
        for qk in key_of.values():
            rows = sorted(ent.get(qk, []))
            data[qk] = "".join(r[2] + "\n" for r in rows).encode()
        write_db(out, data, 5)
    return d1, d4, stats


def build_full_pref(key_of):
    out = WORK / "arm2" / "pref_all"
    if not Path(str(out) + ".dbtype").exists():
        out.parent.mkdir(exist_ok=True)
        keys = sorted(key_of.values())
        blob = "".join(f"{k}\n" for k in keys).encode()
        write_db(out, {k: blob for k in keys}, 6)
    return out


def long_lines(db):
    n = tot = 0
    for v in read_db(db).values():
        for line in v.split(b"\n"):
            if line:
                tot += 1
                n += len(line) > 1023
    return dict(lines=tot, over_1023_chars=n)


# ----------------------------------------------------------------------------- foldseek runs
def run_scoremultimer(aln_db, out_dir, binary=FS):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = out_dir / "report"
    if rep.exists():
        return rep, 0.0
    log = out_dir / "log.txt"
    t = sh(f"{binary} scoremultimer {QUERY} {PANEL} {aln_db} {out_dir}/sm {SM_PAR} --threads {THREADS}", log)
    t += sh(f"{binary} createmultimerreport {QUERY} {PANEL} {out_dir}/sm {rep} {REP_PAR} --threads {THREADS}", log)
    return rep, t


def run_arm2(key_of):
    pref = build_full_pref(key_of)
    aln = WORK / "arm2" / "aln_all"
    t = 0.0
    if not Path(str(aln) + ".dbtype").exists():
        t = sh(f"{FS} structurealign {QUERY} {PANEL} {pref} {aln} {SA_PAR} --threads {THREADS}", WORK / "arm2" / "log.txt")
    return aln, t


# ----------------------------------------------------------------------------- eval helpers
def setup_panels():
    labels = json.loads((T365 / "cplx/labels.json").read_text())
    sids = sorted(labels["complexes"])
    g = json.loads((EQ.T431 / "mm_gallery_clean.json").read_text())
    perm = np.random.default_rng(0).permutation(200)
    test_idx = sorted(perm[100:].tolist())
    assert test_idx == g["panel"]["test_idx"]
    drop = {"gq_exact": set(g["subsets"]["gq_exact"]["drop_gallery"]),
            "gq_dom": set(g["subsets"]["gq_dom"]["drop_gallery"])}
    panels, rels = {}, {m: {} for m in ("exact", "set")}
    for pn in ("heldout100", "gq_exact", "gq_dom", "all200"):
        if pn == "all200":
            gal, q = list(range(200)), list(range(200))
        else:
            ds = drop.get(pn, set())
            gal = [i for i in range(200) if sids[i] not in ds]
            pos = {x: j for j, x in enumerate(gal)}
            q = sorted(pos[i] for i in test_idx if sids[i] not in ds)
        panels[pn] = dict(gal=gal, sids=[sids[i] for i in gal], q=q)
        for m in ("exact", "set"):
            rels[m][pn] = EQ.make_rel(labels, panels[pn]["sids"], m)
    return labels, sids, panels, rels


def roc5_tiebreak(S, sids, rel, qrows, mode):
    """ROC5 where the unscored (-1e9 sentinel) block is ordered 'pess' (FPs first) or 'opt' (positives first)."""
    n = len(sids)
    out = np.full((len(qrows), 3), np.nan)
    for r_i, r in enumerate(qrows):
        pos, fp, ok = rel[r]
        if not ok:
            continue
        di = {s: i for i, s in enumerate(sids)}
        sc = S[r].copy()
        sc[r] = -np.inf
        fpi = np.zeros(n, bool)
        fpi[[di[t] for t in fp]] = True
        for li, lv in enumerate(LEVELS):
            pi = np.zeros(n, bool)
            pi[[di[t] for t in pos[lv]]] = True
            if not pi.any():
                continue
            tb = np.where(pi, 1.0, 0.0) if mode == "pess" else np.where(pi, 0.0, 1.0)
            el = np.isfinite(sc)
            o = np.flatnonzero(el)[np.lexsort((tb[el], -sc[el]))]
            cs = np.cumsum(pi[o])
            fps = np.flatnonzero(fpi[o])[:5]
            s = float(cs[fps].sum()) + (5 - len(fps)) * float(cs[-1])
            out[r_i, li] = s / (5 * pi.sum())
    return out


def tie_stats(S, sids, rel, qrows):
    """# positives / FPs per level that sit in the unscored block (score == -1e9 after fin)."""
    di = {s: i for i, s in enumerate(sids)}
    res = {lv: [0, 0] for lv in LEVELS}
    nfp_tie = nfp = 0
    for r in qrows:
        pos, fp, ok = rel[r]
        if not ok:
            continue
        row = S[r]
        for lv in LEVELS:
            for t in pos[lv]:
                res[lv][1] += 1
                res[lv][0] += row[di[t]] <= -1e8
        for t in fp:
            nfp += 1
            nfp_tie += row[di[t]] <= -1e8
    return {"pos_in_unscored_block": {lv: f"{a}/{b}" for lv, (a, b) in res.items()},
            "fp_in_unscored_block": f"{nfp_tie}/{nfp}"}


# ----------------------------------------------------------------------------- quat_tm arms
def _worker_offset():
    """eval_t365_equalized._worker subtracted 1 from the (0-based) dump indices until it was fixed on
    2026-11-17 ~20:34; the cached quat_mats*.npz were computed under the old (subtract-1) worker.
    Detect the convention so a cold re-run feeds the worker correctly either way."""
    return 1 if "ix[:, 0] - 1" in inspect.getsource(EQ._worker) else 0


def _run_quat(sids, cx, chain_idx, xyz, clen, chain, aln):
    """quat_tm H/S avgTM via eval_t365_equalized._worker; aln values are '1-based' i:j strings
    (the worker subtracts 1)."""
    C, asg = EQ.hungarian_all(chain, chain_idx, cx, sids)
    EQ._G.clear()
    EQ._G.update(qis=[[chain_idx[c] for c in cx[s]["chains"]] for s in sids], clen=clen, aln=aln,
                 chain=chain, asg=asg, xyz=xyz)
    jobs = [(i, j) for i in range(len(sids)) for j in range(len(sids)) if i != j]
    with mp.get_context("fork").Pool(EQ.NPROC) as pool:
        res = pool.map(EQ._worker, jobs, chunksize=64)
    k = len(sids)
    H, S = np.full((k, k), -np.inf), np.full((k, k), -np.inf)
    for i, j, qh, th, qs, ts in res:
        H[i, j], S[i, j] = 0.5 * (qh + th), 0.5 * (qs + ts)
    return H, S


def quat_arms(sids, cx, chain_idx, xyz, clen, fs_aln_db, key_of, name_of):
    """0p quatS/quatH as published (eval_t365_equalized: dump pairs read as 1-based -> off by one),
    0p quatS/quatH index-corrected (_idxfix), and FS exhaustive alignments -> quat_tm (A2q)."""
    cache2 = WORK / f"quat_mats_{VER}.npz"
    if cache2.exists():
        z = np.load(cache2)
        return {k: z[k] for k in z.files}, json.loads((WORK / f"quat_meta_{VER}.json").read_text())
    mats, meta = _quat_arms_v1(sids, cx, chain_idx, xyz, clen, fs_aln_db, key_of, name_of)
    for aa in ("00", "14"):
        tag = f"swrev3d_vc_clean55_polymer_null_aa{aa}"
        chain = EQ.read_chain_tsv(MM0P / f"{tag}.tsv", chain_idx)
        aln = {}
        with open(EQ.WORK / f"aln_{tag}.tsv") as f:
            next(f)
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) > 13 and p[13]:
                    ix = EQ._parse_pairs(p[13]) + _worker_offset()   # 0-based dump -> worker's index convention
                    aln[(chain_idx[p[0]], chain_idx[p[1]])] = ",".join(f"{x}:{y}" for x, y in ix)
        t0 = time.monotonic()
        H, S = _run_quat(sids, cx, chain_idx, xyz, clen, chain, aln)
        mats[f"0p_{tag}__quatH_avgTM_idxfix"], mats[f"0p_{tag}__quatS_avgTM_idxfix"] = H, S
        meta[f"{tag}_idxfix_seconds"] = time.monotonic() - t0
    np.savez(cache2, **mats)
    (WORK / f"quat_meta_{VER}.json").write_text(json.dumps(meta, indent=1, default=str))
    return mats, meta


def _quat_arms_v1(sids, cx, chain_idx, xyz, clen, fs_aln_db, key_of, name_of):
    cache = WORK / "quat_mats.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}, json.loads((WORK / "quat_meta.json").read_text())
    mats, meta = {}, {}
    for aa in (0.0, 1.4):
        tag = f"swrev3d_vc_clean55_polymer_null_aa{int(round(aa * 10)):02d}"
        chain = EQ.read_chain_tsv(MM0P / f"{tag}.tsv", chain_idx)
        C, asg = EQ.hungarian_all(chain, chain_idx, cx, sids)
        qm, qmeta = EQ.quaternary_0p("vc_clean55_polymer_null", aa, chain, chain_idx, cx, sids, asg, xyz, clen,
                                     MM0P / "coords_mm_0p.bin", MM0P / "pairs_all.tsv")
        meta[tag] = qmeta
        for k in ("quatS_avgTM", "quatH_avgTM"):
            mats[f"0p_{tag}__{k}"] = qm[k]
    # FS exhaustive 3Di+AA alignments -> same quat_tm machinery (chain score = FS bits for seeds/Hungarian)
    n = len(chain_idx)
    chain = np.full((n, n), -1e9)
    aln = {}
    idx_of_key = {key_of[fs_name(nm)]: i for nm, i in chain_idx.items()}
    for qk, blob in read_db(fs_aln_db).items():
        a = idx_of_key[qk]
        for line in blob.decode().splitlines():
            p = line.split("\t")
            b = idx_of_key[int(p[0])]
            chain[a, b] = float(p[1])
            P = pairs_from_cigar(int(p[4]), int(p[7]), p[10]) + _worker_offset()
            aln[(a, b)] = ",".join(f"{x}:{y}" for x, y in P)
    C, asg = EQ.hungarian_all(chain, chain_idx, cx, sids)
    EQ._G.clear()
    EQ._G.update(qis=[[chain_idx[c] for c in cx[s]["chains"]] for s in sids], clen=clen, aln=aln,
                 chain=chain, asg=asg, xyz=xyz)
    jobs = [(i, j) for i in range(len(sids)) for j in range(len(sids)) if i != j]
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(EQ.NPROC) as pool:
        res = pool.map(EQ._worker, jobs, chunksize=64)
    k = len(sids)
    for v in ("H", "S"):
        mats[f"fsexh_quat{v}_avgTM"] = np.full((k, k), -np.inf)
    for i, j, qh, th, qs, ts in res:
        mats["fsexh_quatH_avgTM"][i, j] = 0.5 * (qh + th)
        mats["fsexh_quatS_avgTM"][i, j] = 0.5 * (qs + ts)
    meta["fsexh_quat_seconds"] = time.monotonic() - t0
    np.savez(cache, **mats)
    (WORK / "quat_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return mats, meta


# ----------------------------------------------------------------------------- Task 1 discordance
def discordance(mats, panels, rels, pq, sids, cx, seq, key_of, chain_idx, top=12):
    """Per-query FSMM vs 0p quatS(aa14) / A3(aa14): where SFam is lost and Fold gained, and why."""
    zp = "0p_swrev3d_vc_clean55_polymer_null_aa14__quatS_avgTM_idxfix"
    a3 = "A3_0p_m1_aa14"
    fsm = "A1_fsmm_default"
    surv = np.isfinite(mats[fsm])
    nmatch = np.zeros((len(chain_idx), len(chain_idx)), np.int32)
    with open(EQ.WORK / "aln_swrev3d_vc_clean55_polymer_null_aa14.tsv") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            nmatch[chain_idx[p[0]], chain_idx[p[1]]] = p[13].count(":") if len(p) > 13 else 0
    chain = EQ.read_chain_tsv(MM0P / "swrev3d_vc_clean55_polymer_null_aa14.tsv", chain_idx)

    def homo(s):
        ss = {seq[key_of[fs_name(c)]] for c in cx[s]["chains"]}
        return "homo" if len(ss) == 1 else f"hetero({len(ss)} distinct)"

    def matched_len(i, j):
        qc = [chain_idx[c] for c in cx[sids[i]]["chains"]]
        tc = [chain_idx[c] for c in cx[sids[j]]["chains"]]
        sub = chain[np.ix_(qc, tc)]
        a, b = linear_sum_assignment(-sub)
        return [int(nmatch[qc[x], tc[y]]) for x, y in zip(a, b)]

    out = {}
    for lm in ("set", "exact"):
        out[lm] = {}
        for pn in ("heldout100", "all200"):
            p = panels[pn]
            relM = rels[lm][pn][0]
            gal = p["gal"]
            di = {s: i for i, s in enumerate(p["sids"])}
            rows = []
            for qi_, r in enumerate(p["q"]):
                pos, fp, ok = relM[r]
                if not ok:
                    continue
                g = gal[r]
                rec = dict(query=p["sids"][r], n_chains=cx[p["sids"][r]]["n_chains"], kind=homo(p["sids"][r]))
                for li, lv in enumerate(LEVELS):
                    rec[f"{lv}_npos"] = len(pos[lv])
                    for nm, k in (("fsmm", fsm), ("0p_quatS", zp), ("0p_A3", a3)):
                        rec[f"{lv}_roc5_{nm}"] = None if np.isnan(pq[(lm, pn, k)][qi_, li]) else round(float(pq[(lm, pn, k)][qi_, li]), 3)
                for nm, k in (("fsmm", fsm), ("0p_quatS", zp), ("0p_A3", a3)):
                    row = EQ.fin(mats[k])[g][gal]
                    row[r] = -np.inf
                    order = np.argsort(-row, kind="stable")
                    fpset = {di[t] for t in fp}
                    top_fp = [int(x) for x in order if x in fpset][:5]
                    rec[f"{nm}_top5fp"] = [p["sids"][x] for x in top_fp]
                    rec[f"{nm}_top5fp_unscored_by_fsmm"] = int(sum(not surv[g, gal[x]] for x in top_fp))
                    sf = [di[t] for t in pos["sfam"]]
                    if sf:
                        rk = {int(x): n + 1 for n, x in enumerate(order)}
                        rec[f"{nm}_sfam_pos_ranks"] = sorted(rk[x] for x in sf)
                sfp = [di[t] for t in pos["sfam"]]
                rec["sfam_pos_scored_by_fsmm"] = f"{sum(surv[g, gal[x]] for x in sfp)}/{len(sfp)}"
                if sfp:
                    rec["0p_matched_aln_len_best_sfam_pos"] = matched_len(g, gal[sfp[0]])
                if rec["0p_quatS_top5fp"]:
                    rec["0p_matched_aln_len_top_fp"] = matched_len(g, gal[di[rec["0p_quatS_top5fp"][0]]])
                rows.append(rec)

            def dlt(rec, lv, a="0p_quatS"):
                x, y = rec[f"{lv}_roc5_{a}"], rec[f"{lv}_roc5_fsmm"]
                return None if x is None or y is None else round(x - y, 3)
            sf = sorted([r for r in rows if dlt(r, "sfam") is not None], key=lambda r: dlt(r, "sfam"))
            fd = sorted([r for r in rows if dlt(r, "fold") is not None], key=lambda r: -dlt(r, "fold"))
            agg = {}
            for lv in ("sfam", "fold"):
                d = np.array([dlt(r, lv) for r in rows if dlt(r, lv) is not None])
                agg[lv] = dict(n=len(d), n_0p_worse=int((d < 0).sum()), n_0p_better=int((d > 0).sum()),
                               sum_loss=round(float(d[d < 0].sum()), 3), sum_gain=round(float(d[d > 0].sum()), 3),
                               top5_queries_share_of_loss=round(float(np.sort(d)[:5].sum() / min(d[d < 0].sum(), -1e-9)), 3)
                               if (d < 0).any() else None)
            loss_q = [r for r in rows if (dlt(r, "sfam") or 0) < 0]
            agg["sfam_loss_queries_mean_0p_top5fp_unscored_by_fsmm"] = (
                round(float(np.mean([r["0p_quatS_top5fp_unscored_by_fsmm"] for r in loss_q])), 3) if loss_q else None)
            agg["all_queries_mean_0p_top5fp_unscored_by_fsmm"] = round(float(np.mean([r["0p_quatS_top5fp_unscored_by_fsmm"] for r in rows])), 3)
            agg["kind_of_sfam_loss_queries"] = {k: sum(1 for r in loss_q if r["kind"].startswith(k)) for k in ("homo", "hetero")}
            agg["kind_of_all_queries"] = {k: sum(1 for r in rows if r["kind"].startswith(k)) for k in ("homo", "hetero")}
            out[lm][pn] = dict(aggregate=agg,
                               worst_sfam_for_0p=[dict(r, sfam_delta=dlt(r, "sfam"), sfam_delta_A3=dlt(r, "sfam", "0p_A3")) for r in sf[:top]],
                               best_fold_for_0p=[dict(r, fold_delta=dlt(r, "fold"), fold_delta_A3=dlt(r, "fold", "0p_A3")) for r in fd[:top]])
    return out


# ----------------------------------------------------------------------------- main
def main():
    t_start = time.monotonic()
    key_of, name_of, seq = panel_maps()
    info = {"binaries": {}, "runs": {}, "line_length": {}, "build": {}}
    for b in (FS, FS_PATCHED, TOPM_BIN, EQ.BIN_ALN):
        info["binaries"][str(b)] = sha(b)
    for p in (PANEL, Path(str(PANEL) + "_ca"), Path(str(PANEL) + "_ss"), QUERY, T365 / "results/mm_at2_report",
              ORIG_MMTMP / "result_expand_aligned.index", ORIG_MMTMP / "result.index", Path(__file__),
              WORK / "src/sw_topm_t548.cpp", WORK / "fs_patched/src/strucclustutils/scoremultimer.cpp",
              Path((_P("FOLDSEEK") + "/src/strucclustutils/scoremultimer.cpp"))):
        sha(p)
    # ---- A1: stock assembler on FSMM's own stage-2 alignments (wrapper parity vs T365 report)
    a1_aln = ORIG_MMTMP / "result_expand_aligned"
    rep, t = run_scoremultimer(a1_aln, WORK / "sm_A1_stock")
    info["runs"]["A1_stock"] = dict(seconds=t, report_identical_to_T365=(sha(rep) == sha(T365 / "results/mm_at2_report")))
    info["line_length"]["A1_result_expand_aligned"] = long_lines(a1_aln)
    # ---- A2: exhaustive stage-2 structurealign
    a2_aln, t_sa = run_arm2(key_of)
    rep, t = run_scoremultimer(a2_aln, WORK / "sm_A2_stock")
    info["runs"]["A2_stock"] = dict(structurealign_seconds=t_sa, seconds=t)
    info["line_length"]["A2_aln_all"] = long_lines(a2_aln)
    a1 = read_db(a1_aln)
    a2 = read_db(a2_aln)
    same = diff = 0
    for qk, blob in a1.items():
        m2 = {ln.split("\t", 1)[0]: ln for ln in a2.get(qk, b"").decode().splitlines()}
        for ln in blob.decode().splitlines():
            if m2.get(ln.split("\t", 1)[0]) == ln:
                same += 1
            else:
                diff += 1
    info["A2_vs_A1_alignment_identity_on_shared_pairs"] = dict(identical=same, different=diff)
    info["A2_chain_pairs"] = sum(len(v.decode().splitlines()) for v in a2.values())
    info["A1_chain_pairs"] = sum(len(v.decode().splitlines()) for v in a1.values())
    info["stage1_result_chain_pairs"] = sum(len(v.decode().splitlines()) for v in read_db(ORIG_MMTMP / "result").values())
    # ---- A3 / A4
    reports = {"A1_fsmm_default": WORK / "sm_A1_stock" / "report", "A2_fs_exhaustive": WORK / "sm_A2_stock" / "report"}
    info["0p_db"] = {}
    for tag in ("aa00", "aa14"):
        d1, d4, st = build_0p_dbs(tag, key_of, seq)
        info["0p_db"][tag] = st
        info["line_length"][f"0p_m1_{tag}"] = long_lines(d1)
        info["line_length"][f"0p_m4_{tag}"] = long_lines(d4)
        rep, t = run_scoremultimer(d1, WORK / f"sm_A3_{tag}_stock_{VER}")
        info["runs"][f"A3_{tag}_stock"] = dict(seconds=t)
        reports[f"A3_0p_m1_{tag}"] = rep
        # stock binary on the 4-hit DB: proves extra lines are ignored (must equal A3 when hit 1 is first)
        rep4s, t = run_scoremultimer(d4, WORK / f"sm_A4_{tag}_stock_{VER}")
        info["runs"][f"A4_{tag}_stock"] = dict(seconds=t, report_identical_to_A3_stock=(sha(rep4s) == sha(rep)))
        if FS_PATCHED.exists():
            repp, t = run_scoremultimer(d1, WORK / f"sm_A3_{tag}_patched_{VER}", FS_PATCHED)
            info["runs"][f"A3_{tag}_patched"] = dict(seconds=t, report_identical_to_stock=(sha(repp) == sha(rep)))
            rep4, t = run_scoremultimer(d4, WORK / f"sm_A4_{tag}_patched_{VER}", FS_PATCHED)
            info["runs"][f"A4_{tag}_patched"] = dict(seconds=t)
            reports[f"A4_0p_m4_{tag}"] = rep4
    if FS_PATCHED.exists():
        repp, t = run_scoremultimer(a1_aln, WORK / "sm_A1_patched", FS_PATCHED)
        info["runs"]["A1_patched"] = dict(seconds=t, report_identical_to_stock=(sha(repp) == sha(WORK / "sm_A1_stock/report")))
    for k, r in reports.items():
        sha(r)

    # ---- eval
    labels, sids, panels, rels = setup_panels()
    cx = {c["sid"]: c for c in pickle.loads((T365 / "cplx/chains.pkl").read_bytes())["complexes"]}
    names, xs, ys, zs, _, _ = EQ.P.T548.read_coords_full(MM0P / "coords_mm_0p.bin")
    chain_idx = {s: i for i, s in enumerate(names)}
    xyz = [np.stack([x, y, z], 1).astype(np.float64) for x, y, z in zip(xs, ys, zs)]
    clen = [len(x) for x in xyz]
    mats = {}
    for k, r in reports.items():
        mats[k] = M.load_matrix(r, sids)[2]
    ref = np.load(T365 / "results/mm_avgtm.npy")
    info["A1_matrix_equals_mm_avgtm_npy"] = bool(np.array_equal(np.nan_to_num(mats["A1_fsmm_default"], neginf=-9),
                                                               np.nan_to_num(ref, neginf=-9)))
    surv = np.isfinite(mats["A1_fsmm_default"])
    for tag in ("aa00", "aa14"):
        A = mats[f"A3_0p_m1_{tag}"].copy()
        A[~surv] = -np.inf
        mats[f"A3p_0p_m1_{tag}_on_fsmm_prefilter_pairs"] = A
    qm, qmeta = quat_arms(sids, cx, chain_idx, xyz, clen, a2_aln, key_of, name_of)
    mats.update(qm)
    info["quat_meta"] = qmeta
    info["eq_worker_index_offset_at_runtime"] = _worker_offset()
    info["eq_script_sha256_at_runtime"] = sha(EQ.__file__)
    info["quat_cache_note"] = ("quat_mats.npz / quat_mats_v2.npz were computed 2026-11-17 20:04 / 20:24 under the "
                               "old eval_t365_equalized._worker (subtract-1 convention); '_idxfix' keys are the "
                               "correctly indexed 0p arms, unsuffixed 0p quat keys reproduce the published numbers")
    info["finite_complex_pairs_offdiag"] = {k: int(np.isfinite(v).sum() - np.isfinite(np.diag(v)).sum()) for k, v in mats.items()}

    res, pq, ties, tb = {}, {}, {}, {}
    for lm in ("exact", "set"):
        res[lm], ties[lm], tb[lm] = {}, {}, {}
        for pn, p in panels.items():
            res[lm][pn], ties[lm][pn], tb[lm][pn] = {}, {}, {}
            relM_p = rels[lm][pn][0]
            for k, Cm in mats.items():
                Sp = EQ.fin(Cm)[np.ix_(p["gal"], p["gal"])]
                m = M.metrics_for(Sp, p["sids"], relM_p)
                pq[(lm, pn, k)] = m["roc5"][p["q"]]
                res[lm][pn][k] = [round(float(np.nanmean(pq[(lm, pn, k)][:, l])), 4) for l in range(3)]
                ties[lm][pn][k] = tie_stats(Sp, p["sids"], relM_p, p["q"])
                pe = roc5_tiebreak(Sp, p["sids"], relM_p, p["q"], "pess")
                po = roc5_tiebreak(Sp, p["sids"], relM_p, p["q"], "opt")
                tb[lm][pn][k] = dict(pessimistic=[round(float(np.nanmean(pe[:, l])), 4) for l in range(3)],
                                     optimistic=[round(float(np.nanmean(po[:, l])), 4) for l in range(3)])
                pq[(lm, pn, k + "@pess")] = pe
    # paired bootstrap (seed 20261110, 10,000 draws, identical to eval_t365_equalized)
    comps = [("A1_fsmm_default", k) for k in mats if k != "A1_fsmm_default"]
    comps += [("A2_fs_exhaustive", k) for k in mats if k not in ("A1_fsmm_default", "A2_fs_exhaustive")]
    zq = "0p_swrev3d_vc_clean55_polymer_null_aa{}__quatS_avgTM"
    comps += [("A3_0p_m1_aa00", "A4_0p_m4_aa00"), ("A3_0p_m1_aa14", "A4_0p_m4_aa14")]
    for aa in ("00", "14"):
        comps += [(zq.format(aa), zq.format(aa) + "_idxfix"),            # size of the off-by-one bug
                  (zq.format(aa) + "_idxfix", f"A3_0p_m1_aa{aa}"),        # assembler: quat_tm -> scoremultimer
                  ("fsexh_quatS_avgTM", zq.format(aa) + "_idxfix")]      # aligner under quat_tm
    comps += [("A2_fs_exhaustive", "fsexh_quatS_avgTM")]                  # assembler under FS alignments
    comps += [("A1_fsmm_default@pess", k + "@pess") for k in ("A3_0p_m1_aa14", "A2_fs_exhaustive",
                                                               zq.format("14") + "_idxfix")]
    deltas = {}
    for lm in ("exact", "set"):
        deltas[lm] = {}
        for pn, p in panels.items():
            dr = np.random.default_rng(20261110).integers(0, len(p["q"]), (10000, len(p["q"])))
            deltas[lm][pn] = {f"{b} - {a}": EQ.boot(pq[(lm, pn, b)], pq[(lm, pn, a)], dr)
                              for a, b in comps if (lm, pn, a) in pq and (lm, pn, b) in pq}
    # parity of recomputed quatS vs the equalized JSON
    old = json.loads((ROOT / "results/multimer_t365_equalized_comparison.json").read_text())["results"]
    par = {}
    for lm in ("exact", "set"):
        for pn in panels:
            for k in qm:
                if k.startswith("0p_") and not k.endswith("_idxfix"):
                    par[f"{lm}/{pn}/{k}"] = float(np.max(np.abs(np.array(old[lm][pn][k]["roc5"]) - np.array(res[lm][pn][k]))))
    info["quat_recompute_roc5_max_abs_diff_vs_equalized_json"] = max(par.values())
    disc = discordance(mats, panels, rels, pq, sids, cx, seq, key_of, chain_idx)
    # telescoping decomposition of (published quatS - FSMM) into prefilter / aligner / assembler / index bug
    decomp = {}
    for lm in ("set", "exact"):
        decomp[lm] = {}
        for pn in panels:
            D = deltas[lm][pn]
            neg = lambda v: [round(-v[0], 4), round(-v[2], 4), round(-v[1], 4)]
            decomp[lm][pn] = {}
            for aa in ("00", "14"):
                pub, fix = zq.format(aa), zq.format(aa) + "_idxfix"
                a3 = f"A3_0p_m1_aa{aa}"
                rows = {"stage1_prefilter (A2-A1)": D["A2_fs_exhaustive - A1_fsmm_default"],
                        "stage2_aligner_55D_vs_3Di+AA (A3-A2)": D[f"{a3} - A2_fs_exhaustive"],
                        "stage3_assembler_quat_tm_vs_scoremultimer (quatS_fix-A3)": [neg(v) for v in D[f"{a3} - {fix}"]],
                        "index_off_by_one (quatS_published-quatS_fix)": [neg(v) for v in D[f"{fix} - {pub}"]],
                        "total (quatS_published-A1)": D[f"{pub} - A1_fsmm_default"]}
                decomp[lm][pn][f"aa{aa}"] = {k: {"sfam": v[1], "fold": v[2]} for k, v in rows.items()}
    np.savez_compressed(WORK / "complex_matrices.npz", sids=np.array(sids), **mats)
    pq_dump = {f"{lm}|{pn}|{k}": v.tolist() for (lm, pn, k), v in pq.items()}
    (WORK / "perquery_roc5.json").write_text(json.dumps(pq_dump))
    sha(WORK / "complex_matrices.npz"), sha(WORK / "perquery_roc5.json")
    summary = {"meta": {"task": "T365 0p via Foldseek scoremultimer (apples-to-apples)", "csls": 0.0,
                        "metric": "ROC5 (fam,sfam,fold) per query, mean; panels/labels/bootstrap identical to eval_t365_equalized.py",
                        "bootstrap": "10,000 paired draws over queries, rng seed 20261110; delta = B - A [mean, 2.5%, 97.5%]",
                        "complex_score": "max over scoremultimer assignments of 0.5*(qTM+tTM) (t365_mm_eval.load_matrix)",
                        "params": {"structurealign_stage2": SA_PAR, "scoremultimer": SM_PAR, "createmultimerreport": REP_PAR},
                        "topm": "sw_topm_t548: M=4, cross-band mask w=10, min 20 matched pairs for hits 2-4, comp-bias on, csls 0",
                        "panels": {pn: dict(n_queries=len(p["q"]), n_gallery=len(p["gal"])) for pn, p in panels.items()},
                        "seconds": round(time.monotonic() - t_start, 1)},
               "checks": info, "roc5": res, "roc5_tiebreak": tb, "unscored_block": ties, "deltas": deltas,
               "decomposition_of_published_gap": decomp,
               "discordance_fsmm_vs_0p_aa14": disc,
               "provenance_sha256": PROV}
    summary["meta"]["script_sha256"] = sha(__file__)
    OUT_JSON.write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {OUT_JSON}")
    for lm in ("set", "exact"):
        print(f"\n== labels={lm}  ROC5 [fam,sfam,fold]   heldout100 | gq_dom | all200")
        for k in mats:
            print(f"  {k:58s} {res[lm]['heldout100'][k]} {res[lm]['gq_dom'][k]} {res[lm]['all200'][k]}")


if __name__ == "__main__":
    main()
