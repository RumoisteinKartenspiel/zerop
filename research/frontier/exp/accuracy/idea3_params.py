"""Idea 3: engine-parameter sweep (one at a time around the paper's values) on half-A subset queries; finalists on half B.
usage: idea3_params.py A|B name '--flag val ...'  (extra flags override the benchmark flags; later args win)"""
import sys, json, numpy as np, common as C
sys.path.insert(0, C.BASE + "/harness"); import frontier as F
h, name, extra = sys.argv[1], sys.argv[2], sys.argv[3].split() if len(sys.argv) > 3 else []
out = f"runs/p_{h}_{name}.tsv"
tsv, sec = F.search(F.STOCK_DB, out, queries="sub", threads=4, extra=extra)
import os
F_q = open(C.HERE + f"q_sub_{h}.txt").read().split()
