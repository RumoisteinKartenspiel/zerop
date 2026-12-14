"""Shortlist overlap: overlap.py CANDS.tsv REF.tsv -> mean per-query |cands ∩ ref| / |ref| (ref = targets of a stock-Stage-1 run, i.e. stock top-1000)."""
import sys
from collections import defaultdict
def sets(fn):
    d = defaultdict(set)
    for l in open(fn):
        p = l.rstrip("\n").split("\t"); d[p[0]].add(p[1])
    return d
a, b = sets(sys.argv[1]), sets(sys.argv[2])
qs = sorted(set(a) & set(b)); fr = [len(a[q] & b[q]) / len(b[q]) for q in qs]
print("queries", len(qs), "mean |cands|", sum(len(a[q]) for q in qs) / len(qs), "mean |ref|", sum(len(b[q]) for q in qs) / len(qs),
      "mean overlap/|ref| %.3f  min %.3f" % (sum(fr) / len(fr), min(fr)))
