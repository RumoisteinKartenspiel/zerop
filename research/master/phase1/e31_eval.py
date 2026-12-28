"""E31: zerop v2 (b369db8) with 10,000 candidates on SCOPe40 (test folds) and CATH S40 (q1000): ROC5 (exclusive) with 95 % intervals over folds / topologies, and paired differences to v2 with 1,000
candidates and to this work (TM ranking "dp", family ranking) with 10,000. usage: e31_eval.py scope|cath NEW.tsv OUT.json"""
import sys, json, os; W = "/home/noahh/frontier_testbed/zerop_master"; SH = "/dev/shm/zerop_master"; B, new, out = sys.argv[1:4]; O = W + "/e_review/nm/e25/"
if B == "cath": sys.path.insert(0, W + "/h_cath/scripts"); import zeval as Z; E = Z.cath_evaluator("q1000"); old = SH + "/v2/v2_cath_all_diag_r3d.tsv"
else: sys.path.insert(0, W + "/bin"); import zeval as Z; E = Z.scope_evaluator("test"); old = SH + "/v2/v2_scope_diag_r3d_r1.tsv"
import glob; T = {"v2 10,000": new, "v2 1,000": old, "this work, TM": O + B + "_10000_dp.tsv"}; fam = [f for f in glob.glob(O + "*") if B in os.path.basename(f) and ("bgeo" in f or "family" in f)]
if fam: T["this work, family"] = fam[0]
T = {k: v for k, v in T.items() if os.path.exists(v) or print("missing", v)}; LV = ("family", "superfamily", "fold"); R = {k: E.eval_tsv(p) for k, p in T.items()}; res = {"files": T}
for k, r in R.items(): res[k] = {l: E.bootstrap_ci(r, "excl", l) for l in LV}; print("%-20s" % k, "  ".join("%.3f [%.3f, %.3f]" % tuple(res[k][l]) for l in LV), flush=True)
for k in R:
    if k != "v2 10,000": res["v2 10,000 - " + k] = {l: E.paired_bootstrap(R["v2 10,000"], R[k], "excl", l) for l in LV}; print("  v2 10,000 minus %-20s" % k, "  ".join("%+.3f [%+.3f, %+.3f]" % tuple(res["v2 10,000 - " + k][l]) for l in LV), flush=True)
json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
