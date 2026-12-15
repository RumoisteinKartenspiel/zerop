"""2-fold cross-fitted WCCN hit list: rows of TEST queries from the DEV-fitted run, rows of DEV queries from the
TEST-fitted run (so no query is searched with a metric fitted on its own labels). usage: crossfit_merge.py DEVFIT.tsv TESTFIT.tsv OUT.tsv"""
import sys, os
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
dev = V.scope_split()
with open(sys.argv[3] + ".tmp", "w") as o:
    for l in open(sys.argv[1]):
        if l.split("\t", 1)[0] not in dev: o.write(l)
    for l in open(sys.argv[2]):
        if l.split("\t", 1)[0] in dev: o.write(l)
os.replace(sys.argv[3] + ".tmp", sys.argv[3])
