"""Shared SCOPe40 test bed for the zerop frontier experiments. Import: sys.path.insert(0, HARNESS_DIR).

    S = load()                      # names, L, off, feat (Nres x 55 float32), tier0 (N x 512), ca, seq, seg, lab
    db = make_db("exp/x/db", feat=F2, tier0=T2, ca=CA2)   # stock 0PDBv4 DB with replaced arrays
    tsv, sec = search(db, "exp/x/hits.tsv", queries="sub")  # stock engine, benchmark flags
    m = evaluate_tsv(tsv, queries="sub")                   # ROC1/ROC5 fam/sf/fold, sens@FDR

Query sets: "sub" = fixed 2,000-query subset (fast, for sweeps), "all" = all 11,211 (for finalists).
Targets are always all 11,211 domains; self hits are excluded. Jobs run at normal priority (user decision 2026-12-14).
"""
import json, os, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

BASE = Path("$TESTBED")
PREP = BASE / "data" / "prep"
REPO = BASE / "zerop"
BIN = REPO / "bin"
STOCK_DB = PREP / "db" / "scope40"
Q_SUB_DB = PREP / "db" / "q_sub"     # stock DB of the 2,000 subset queries (full precision)
TMP = BASE / "tmp"
os.environ.setdefault("TMPDIR", str(TMP))
sys.path.insert(0, str(REPO / "benchmarks" / "compact_bench"))
from run_bench import evaluate, read_zerop_hits, agreement   # noqa: E402

TOPK = 1000
FLAGS = ["--cos-scale", "55.0", "--cos-shift", "-20.0", "--gap-open", "21.0", "--gap-extend", "2.1",
         "--csls", "0.0", "--aa-weight", "1.4", "--rev", "--comp-bias"]


class Set:
    pass


def load(prefix=PREP / "set"):
    """Arrays of the reference-featurized SCOPe40 set (memory-mapped where large)."""
    S = Set(); prefix = str(prefix)
    S.names = Path(prefix + ".names.txt").read_text().split()
    N = len(S.names)
    raw = np.memmap(prefix + ".coords.bin", np.uint8, "r"); pos = 4; S.L = np.zeros(N, np.int64); S.ca, S.seq = [], []
    for i in range(N):
        k, = struct.unpack_from("<i", raw, pos); pos += 4 + k
        L, = struct.unpack_from("<i", raw, pos); pos += 4; S.L[i] = L
        S.ca.append(np.frombuffer(raw, np.float32, 3 * L, pos).reshape(3, L).T.copy()); pos += 12 * L
        S.seq.append(bytes(raw[pos:pos + L]).decode()); pos += 2 * L
    S.off = np.r_[0, np.cumsum(S.L)]
    S.feat = np.memmap(prefix + ".feat.bin", np.float32, "r").reshape(-1, 55)
    S.tier0 = np.memmap(prefix + ".tier0.bin", np.float32, "r").reshape(N, 512)
    segp = Path(prefix + ".seg.bin")
    S.seg = np.fromfile(segp, "<i4") if segp.exists() else None
    S.lab = dict(l.split() for l in (PREP / "lookup.tsv").read_text().splitlines())
    assert S.feat.shape[0] == S.off[-1]
    return S


def write_raw_set(prefix, S, feat=None, tier0=None, ca=None, seq=None):
    """coords.bin / feat.bin / tier0.bin / names.txt with optional replacements (same entry order)."""
    prefix = str(prefix); Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    feat = S.feat if feat is None else feat; tier0 = S.tier0 if tier0 is None else tier0
    ca = S.ca if ca is None else ca; seq = S.seq if seq is None else seq
    with open(prefix + ".coords.bin", "wb") as f:
        f.write(struct.pack("<i", len(S.names)))
        for i, nm in enumerate(S.names):
            L = int(S.L[i]); b = nm.encode()
            f.write(struct.pack("<i", len(b))); f.write(b); f.write(struct.pack("<i", L))
            f.write(np.ascontiguousarray(np.asarray(ca[i], np.float32).T).tobytes())
            f.write(seq[i].encode()); f.write(b"A" * L)
    np.ascontiguousarray(feat, np.float32).tofile(prefix + ".feat.bin")
    np.ascontiguousarray(tier0, np.float32).tofile(prefix + ".tier0.bin")
    Path(prefix + ".names.txt").write_text("".join(n + "\n" for n in S.names))
    return prefix


def make_db(db_prefix, S=None, **repl):
    """Stock 0PDBv4 DB (feat as int8, tier0 as fp16) from the set with replaced arrays."""
    S = S or load(); db_prefix = str(db_prefix); raw = write_raw_set(db_prefix + "_raw", S, **repl)
    subprocess.run([str(BIN / "sw_fast_0p_mmap"), "createdb", raw + ".coords.bin", raw + ".feat.bin",
                    raw + ".tier0.bin", db_prefix, "--dim", "55", "--tier0-dim", "512"], check=True, capture_output=True)
    for e in (".coords.bin", ".feat.bin", ".tier0.bin", ".names.txt"):
        os.unlink(raw + e)
    return db_prefix


def query_names(queries="sub"):
    names = (PREP / "domains.txt").read_text().split()
    if queries == "all":
        return names
    return (PREP / "queries_sub.txt").read_text().split()


def search(tdb, out_tsv, queries="sub", qdb=None, cands_tsv=None, rescore3d=True, threads=6, topk=TOPK, extra=()):
    """Stock engine with the benchmark flags; returns (tsv path, seconds).

    Default (qdb=None): queries are looked up BY NAME IN tdb, so query and target use the same
    (possibly modified) representation. qdb=Q_SUB_DB / STOCK_DB searches full-precision stock queries
    against tdb instead (Q_SUB_DB holds the 2,000 subset queries; with a qdb the `queries` argument only
    matters for evaluation). cands_tsv: a "query<TAB>target" file replacing the engine's own Stage-1
    (names must exist in tdb; needs qdb=None)."""
    out_tsv = str(out_tsv); Path(out_tsv).parent.mkdir(parents=True, exist_ok=True)
    qarg = str(qdb) if qdb is not None else str(PREP / ("domains.txt" if queries == "all" else "queries_sub.txt"))
    cmd = [str(BIN / "sw_fast_0p_mmap"), "search", qarg, str(tdb), out_tsv, "--topk", str(topk),
           "--max-out", str(topk), "--threads", str(threads)] + FLAGS + (["--rescore3d"] if rescore3d else []) + list(map(str, extra))
    if cands_tsv is not None:
        cmd += ["--cands-tsv", str(cands_tsv)]
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stderr[-2000:])
    return out_tsv, time.time() - t


def evaluate_hits(hits, queries="sub"):
    S_lab = dict(l.split() for l in (PREP / "lookup.tsv").read_text().splitlines())
    allnames = (PREP / "domains.txt").read_text().split()
    qn = set(query_names(queries))
    return evaluate_subset(hits, S_lab, allnames, qn)


def evaluate_subset(hits, lab, allnames, qset):
    """run_bench.evaluate restricted to a query subset (class sizes still count all domains)."""
    import run_bench
    full = {q: v for q, v in hits.items() if q in qset}
    # evaluate() iterates over `names` for queries and uses them for class counts; patch via a wrapper
    return _evaluate(full, lab, allnames, [n for n in allnames if n in qset])


def _evaluate(hits, lab, names, qnames, rng_seed=1):
    from collections import Counter
    fam = {n: lab[n] for n in names}; sf = {n: ".".join(lab[n].split(".")[:3]) for n in names}; fold = {n: ".".join(lab[n].split(".")[:2]) for n in names}
    cf, cs, cfo = Counter(fam.values()), Counter(sf.values()), Counter(fold.values())
    levels = ("family", "superfamily", "fold"); roc = {lv: {"roc1": [], "roc5": []} for lv in levels}; pooled = []
    for q in qnames:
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
                elif (lv == "family" and fam[t] == fam[q]) or (lv == "superfamily" and sf[t] == sf[q] and fam[t] != fam[q]) or (lv == "fold" and sf[t] != sf[q]):
                    tp += 1
            at += [tp] * (5 - len(at))
            roc[lv]["roc1"].append(at[0] / npos[lv]); roc[lv]["roc5"].append(np.mean(at) / npos[lv])
        for t, s in ranked:
            if sf[t] == sf[q]:
                pooled.append((s, 1))
            elif fold[t] != fold[q]:
                pooled.append((s, 0))
    rng = np.random.default_rng(rng_seed); out = {}
    for lv in levels:
        r5 = np.array(roc[lv]["roc5"]); boot = [r5[rng.integers(0, len(r5), len(r5))].mean() for _ in range(1000)]
        out[lv] = {"n_queries": len(r5), "roc1": float(np.mean(roc[lv]["roc1"])), "roc5": float(r5.mean()),
                   "roc5_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    total_pos = sum(cs[sf[q]] - 1 for q in qnames)
    pooled.sort(key=lambda x: -x[0]); lab_ = np.array([p[1] for p in pooled]); sc = np.array([p[0] for p in pooled])
    tp = np.cumsum(lab_); fp = np.cumsum(1 - lab_); last = np.r_[sc[1:] != sc[:-1], True]
    tp, fp = tp[last], fp[last]; fdr = fp / np.maximum(tp + fp, 1)
    for a in (0.01, 0.05, 0.10):
        ok = fdr <= a; out[f"sens_at_fdr{int(a * 100)}"] = float(tp[ok].max() / total_pos) if ok.any() else 0.0
    return out


def evaluate_tsv(tsv, queries="sub"):
    return evaluate_hits(read_zerop_hits(tsv), queries)


def short(m):
    return "ROC5 fam/sf/fold %.3f/%.3f/%.3f  sens@FDR1/5/10 %.3f/%.3f/%.3f" % (
        m["family"]["roc5"], m["superfamily"]["roc5"], m["fold"]["roc5"], m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"])


if __name__ == "__main__":   # frontier.py eval HITS.tsv [sub|all]
    m = evaluate_tsv(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "sub"); print(short(m)); print(json.dumps(m))
