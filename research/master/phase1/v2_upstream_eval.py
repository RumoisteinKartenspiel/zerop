"""Upstream (0p preprint, Boger & Doudna) evaluation protocol for hit TSVs: exclusive ROC1 and ROC5 per query
(Fam / SFam / Fold for SCOPe40, S35 / H / T for CATH S40), mean over a query panel, 95 % CI from the paired
query-fold (topology) cluster bootstrap, 10,000 draws, seed 20261107.

Metric = upstream lib/i22_t352_common.py:perq_roc5 generalised to n_fp in (1, 5) as in
core/conformal_c1c2.py:perq_roc_multi: rank the gallery (alignable domains, self removed) by score, unscored targets
-inf after all scored ones in gallery order (stable argsort); TP levels exclusive; FP = other fold / topology; missing FPs
count the final TP total. Bootstrap = lib/t470_common.py:cluster_draws + boot_mean (copied below, MIT, zerop v2 b369db8).

usage: v2_upstream_eval.py OUT.json BENCH(scope|cath) TAG=PATH[:SCORECOL] ... [--ref TAG] [--ref TAG]
Panels: scope: all (11,202 = upstream scope_all), test (our fold-disjoint TEST, 7,814), dev (3,388);
        cath: q1000 (our CATH list), unseen (CATH S40 domains whose topology is absent from our q1000 topologies).
Upstream's heldout10203 (scope_all minus their sealed q1000) and cath unseen6146 need their q1000 lists, which are not public."""
import sys, os, json, io, numpy as np

BOOT_SEED = 20261107
N_DRAW = 10000


def cluster_draws(cluster_ids, n_draw=N_DRAW, seed=BOOT_SEED):   # upstream t470_common.cluster_draws (verbatim logic)
    cid = np.asarray(cluster_ids)
    uniq, inv = np.unique(cid, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), (n_draw, len(uniq)))
    mat = np.zeros((n_draw, len(cid)), np.float32)
    for k, m in enumerate(members):
        cnt = (pick == k).sum(1).astype(np.float32)
        mat[:, m] = cnt[:, None]
    return mat, len(uniq)


def boot_mean(pq, mult):   # upstream t470_common.boot_mean
    ok = np.isfinite(pq)
    v = np.where(ok, pq, 0.0)
    return (mult @ v) / np.maximum(mult @ ok.astype(np.float32), 1e-9)


class Bench:
    def __init__(self, bench):
        W = "/home/noahh/frontier_testbed"
        if bench == "scope":
            lab = dict(l.split()[:2] for l in open(W + "/data/prep/lookup.tsv"))
            sp = W + "/zerop_master/phase0/split/scope11202_"
            self.ids = open(sp + "all.txt").read().split()
            cut = (4, 3, 2)
            self.panels = {"all": self.ids, "test": open(sp + "test.txt").read().split(), "dev": open(sp + "dev.txt").read().split()}
        else:
            H = W + "/zerop_master/h_cath"
            lab = dict(l.split()[:2] for l in open(H + "/data/lookup.tsv"))
            self.ids = open(H + "/data/domains.txt").read().split()
            cut = (5, 4, 3)
            q = open(H + "/queries_q1000.txt").read().split()
            qt = {".".join(lab[d].split(".")[:3]) for d in q}
            self.panels = {"q1000": q, "unseen": [d for d in self.ids if ".".join(lab[d].split(".")[:3]) not in qt]}
            self.n_dev_topologies = len(qt)
        assert len(self.ids) == len(set(self.ids))
        self.N = len(self.ids)
        self.di = {d: i for i, d in enumerate(self.ids)}
        enc = lambda k: np.unique([".".join(lab[d].split(".")[:k]) for d in self.ids], return_inverse=True)[1]
        self.fam_arr, self.sfam_arr, self.fold_arr = (enc(k) for k in cut)
        self.queries = list(dict.fromkeys(q for p in self.panels.values() for q in p))
        self.qrow = {q: i for i, q in enumerate(self.queries)}


def opener(path):
    if path.endswith(".zst"):
        import zstandard
        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb")))
    return open(path)


def load(B, path, col):
    S = np.full((len(B.queries), B.N), -np.inf, np.float64 if B.N < 20000 else np.float32)   # float32 for CATH (RAM)
    n = 0
    with opener(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= col:
                continue
            q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
            r = B.qrow.get(q); c = B.di.get(t)
            if r is None or c is None or q == t:
                continue
            v = float(p[col])
            if v > S[r, c]:
                S[r, c] = v
            n += 1
    return S, n


def perq_roc(S, B, cutoffs=(1, 5)):
    out = {k: np.full((len(B.queries), 3), np.nan) for k in cutoffs}
    ar = np.arange(B.N)
    for r, q in enumerate(B.queries):
        qi = B.di[q]
        ok = np.ones(B.N, bool); ok[qi] = False
        o = ar[ok][np.argsort(-S[r][ok], kind="stable")]
        qf, qs, qd = B.fam_arr[qi], B.sfam_arr[qi], B.fold_arr[qi]
        is_f = B.fam_arr[o] == qf
        is_s = (B.sfam_arr[o] == qs) & ~is_f
        is_d = (B.fold_arr[o] == qd) & (B.sfam_arr[o] != qs)
        negs = np.flatnonzero(B.fold_arr[o] != qd)
        for k, m in enumerate((is_f, is_s, is_d)):
            n_tot = int(m.sum())
            if n_tot <= 0:
                continue
            cs = np.cumsum(m)
            for n_fp in cutoffs:
                fp = negs[:n_fp]
                out[n_fp][r, k] = (float(cs[fp].sum()) + (n_fp - len(fp)) * float(cs[-1])) / (n_fp * n_tot)
    return out


def main():
    a = sys.argv[1:]
    out, bench = a[0], a[1]
    refs = [a[i + 1] for i, x in enumerate(a) if x == "--ref"]
    specs = [x for i, x in enumerate(a[2:], 2) if x != "--ref" and a[i - 1] != "--ref"]
    B = Bench(bench)
    PQ, src = {}, {}
    for s in specs:
        tag, rest = s.split("=", 1)
        path, col = (rest.rsplit(":", 1) if rest.rsplit(":", 1)[-1].isdigit() else (rest, "2"))
        if not os.path.exists(path):
            print("missing", tag, path, flush=True); continue
        S, n = load(B, path, int(col))
        PQ[tag] = perq_roc(S, B); src[tag] = {"path": path, "score_col": int(col), "pairs": n}
        print(f"loaded {tag}: {n} pairs", flush=True)
        del S
    lv = ("fam", "sfam", "fold") if bench == "scope" else ("S35", "H", "T")
    res = {"bench": bench, "protocol": __doc__.split("\n\n")[0], "boot": {"draws": N_DRAW, "seed": BOOT_SEED},
           "panels": {p: len(v) for p, v in B.panels.items()}, "sources": src, "cells": {}}
    if bench == "cath":
        res["n_dev_topologies"] = B.n_dev_topologies
    for p, qs in B.panels.items():
        idx = np.array([B.qrow[q] for q in qs])
        mult, ncl = cluster_draws(B.fold_arr[[B.di[q] for q in qs]])
        for tag, pq in PQ.items():
            cell = res["cells"].setdefault(tag, {}).setdefault(p, {"n_queries": len(qs), "n_clusters": ncl})
            for n_fp in (1, 5):
                v = pq[n_fp][idx]; bm = boot_mean(v, mult)
                cell[f"roc{n_fp}"] = {l: [float(np.nanmean(v[:, k])), *np.quantile(bm[:, k], [.025, .975]).tolist()] for k, l in enumerate(lv)}
                for ref in refs:
                    if ref == tag or ref not in PQ:
                        continue
                    d = v - PQ[ref][n_fp][idx]; bd = boot_mean(d, mult)
                    cell.setdefault("diff", {}).setdefault(ref, {})[f"roc{n_fp}"] = {
                        l: [float(np.nanmean(d[:, k])), *np.quantile(bd[:, k], [.025, .975]).tolist()] for k, l in enumerate(lv)}
        print(p, len(qs), " | ".join(f"{t} R5 " + "/".join(f"{res['cells'][t][p]['roc5'][l][0]:.3f}" for l in lv) for t in PQ), flush=True)
    json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
