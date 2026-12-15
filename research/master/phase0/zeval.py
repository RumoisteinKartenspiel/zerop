"""Benchmark evaluation following the zerop paper protocol (Boger & Doudna 2026, Methods 4.5) plus Foldseek-style
sens@FDR.

- ROC1/ROC5 per query at three levels with EXCLUSIVE positives (family: same family; superfamily: same superfamily,
  other family; fold: same fold, other superfamily) and INCLUSIVE positives (family; superfamily incl. family; fold
  incl. superfamily). False positives: different fold (SCOPe) / different topology (CATH: levels S35/H/T mapped to
  family/superfamily/fold slots by the caller's label strings "C.A.T.H.S35").
- Queries without positives at a level are skipped at that level (as in the Foldseek benchmark).
- Paired cluster bootstrap: 10,000 replicates resampling whole clusters (folds / topologies) with replacement;
  per-query values of two methods are resampled together.

API:
  E = Evaluator(labels: dict name->label 'a.b.c.d', universe: list of target names, queries: list)
  r = E.eval_tsv(path)  -> dict with per-query arrays and summary
  diff = E.paired_bootstrap(r1, r2, key=('excl','superfamily','roc5'))
"""
import numpy as np
from collections import Counter, defaultdict

LEVELS = ("family", "superfamily", "fold")


def read_hits(path, score_col=2):
    hits = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= score_col:
                continue
            hits[p[0]].append((p[1], float(p[score_col])))
    return hits


class Evaluator:
    def __init__(self, labels, universe, queries, depth=4):
        self.lab = labels
        self.universe = list(universe)
        uset = set(self.universe)
        self.queries = [q for q in queries if q in uset]
        cut = lambda n, k: ".".join(labels[n].split(".")[:k])
        self.fam = {n: cut(n, depth) for n in self.universe}
        self.sf = {n: cut(n, depth - 1) for n in self.universe}
        self.fold = {n: cut(n, depth - 2) for n in self.universe}
        self.cf, self.cs, self.cfo = Counter(self.fam.values()), Counter(self.sf.values()), Counter(self.fold.values())
        self.cluster = np.array([self.fold[q] for q in self.queries])

    def npos(self, q, lv, mode):
        f, s, o = self.cf[self.fam[q]], self.cs[self.sf[q]], self.cfo[self.fold[q]]
        if mode == "excl":
            return {"family": f - 1, "superfamily": s - f, "fold": o - s}[lv]
        return {"family": f - 1, "superfamily": s - 1, "fold": o - 1}[lv]

    def is_pos(self, q, t, lv, mode):
        if mode == "excl":
            if lv == "family": return self.fam[t] == self.fam[q]
            if lv == "superfamily": return self.sf[t] == self.sf[q] and self.fam[t] != self.fam[q]
            return self.fold[t] == self.fold[q] and self.sf[t] != self.sf[q]
        if lv == "family": return self.fam[t] == self.fam[q]
        if lv == "superfamily": return self.sf[t] == self.sf[q]
        return self.fold[t] == self.fold[q]

    def eval_hits(self, hits):
        nq = len(self.queries)
        res = {m: {lv: {"roc1": np.full(nq, np.nan), "roc5": np.full(nq, np.nan)} for lv in LEVELS} for m in ("excl", "incl")}
        pooled = []
        uset = set(self.universe)
        for qi, q in enumerate(self.queries):
            ranked = sorted((h for h in hits.get(q, []) if h[0] in uset and h[0] != q), key=lambda x: -x[1])
            for m in ("excl", "incl"):
                for lv in LEVELS:
                    n = self.npos(q, lv, m)
                    if n <= 0:
                        continue
                    tp, fp, at = 0, 0, []
                    for t, s in ranked:
                        if self.fold[t] != self.fold[q]:
                            fp += 1; at.append(tp)
                            if fp == 5: break
                        elif self.is_pos(q, t, lv, m):
                            tp += 1
                    at += [tp] * (5 - len(at))
                    res[m][lv]["roc1"][qi] = at[0] / n
                    res[m][lv]["roc5"][qi] = np.mean(at) / n
            for t, s in ranked:
                if self.sf[t] == self.sf[q]: pooled.append((s, 1))
                elif self.fold[t] != self.fold[q]: pooled.append((s, 0))
        total_pos = sum(self.cs[self.sf[q]] - 1 for q in self.queries)
        out = {"per_query": res, "n_queries": nq}
        if pooled:
            pooled.sort(key=lambda x: -x[0]); lab_ = np.array([p[1] for p in pooled]); sc = np.array([p[0] for p in pooled])
            tp = np.cumsum(lab_); fp = np.cumsum(1 - lab_); last = np.r_[sc[1:] != sc[:-1], True]
            tp, fp = tp[last], fp[last]; fdr = fp / np.maximum(tp + fp, 1)
            for a in (0.01, 0.05, 0.10):
                ok = fdr <= a
                out[f"sens_at_fdr{int(a * 100)}"] = float(tp[ok].max() / total_pos) if ok.any() else 0.0
        out["summary"] = {m: {lv: {k: float(np.nanmean(v)) for k, v in res[m][lv].items()} for lv in LEVELS} for m in res}
        return out

    def eval_tsv(self, path, score_col=2):
        return self.eval_hits(read_hits(path, score_col))

    def _cluster_sums(self, vals):
        ok = ~np.isnan(vals)
        cl, inv = np.unique(self.cluster[ok], return_inverse=True)
        s = np.bincount(inv, weights=vals[ok]); c = np.bincount(inv)
        return s, c, cl

    def bootstrap_ci(self, r, mode="excl", lv="superfamily", metric="roc5", B=10000, seed=0):
        v = r["per_query"][mode][lv][metric]
        s, c, _ = self._cluster_sums(v)
        rng = np.random.default_rng(seed); idx = rng.integers(0, len(s), (B, len(s)))
        bs = s[idx].sum(1) / c[idx].sum(1)
        return float(np.nanmean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def paired_bootstrap(self, r1, r2, mode="excl", lv="superfamily", metric="roc5", B=10000, seed=0):
        """Difference r1 - r2 of the query-mean, 95 % CI from resampling whole clusters (same draw for both)."""
        a = r1["per_query"][mode][lv][metric]; b = r2["per_query"][mode][lv][metric]
        ok = ~np.isnan(a) & ~np.isnan(b)
        d = np.where(ok, a - b, np.nan)
        s, c, _ = self._cluster_sums(d)
        rng = np.random.default_rng(seed); idx = rng.integers(0, len(s), (B, len(s)))
        bs = s[idx].sum(1) / c[idx].sum(1)
        return float(np.nanmean(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def scope_evaluator(queries="all"):
    """SCOPe40 11,202 set; queries: 'all' | 'dev' | 'test' | 'sub' (2,000 subset ∩ 11,202) | list."""
    base = "/home/noahh/frontier_testbed/zerop_master/phase0/split/"
    lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv"))
    uni = open(base + "scope11202_all.txt").read().split()
    if isinstance(queries, str):
        if queries == "sub":
            qs = open("/home/noahh/frontier_testbed/data/prep/queries_sub.txt").read().split()
        else:
            qs = open(base + f"scope11202_{queries}.txt").read().split()
    else:
        qs = list(queries)
    return Evaluator(lab, uni, qs)


def fmt(r, mode="excl"):
    s = r["summary"][mode]
    return "%s ROC5 %.3f/%.3f/%.3f sens %.3f/%.3f/%.3f" % (mode, s["family"]["roc5"], s["superfamily"]["roc5"], s["fold"]["roc5"],
                                                          r.get("sens_at_fdr1", 0), r.get("sens_at_fdr5", 0), r.get("sens_at_fdr10", 0))


if __name__ == "__main__":
    import sys
    E = scope_evaluator(sys.argv[2] if len(sys.argv) > 2 else "all")
    r = E.eval_tsv(sys.argv[1])
    print(fmt(r, "excl")); print(fmt(r, "incl"))
    for lv in LEVELS:
        print(lv, "excl ROC5 %.4f [%.4f, %.4f]" % E.bootstrap_ci(r, "excl", lv))
