"""E25: ROC5 (exclusive) with 95 % intervals over folds / topologies, and paired differences. usage: e25_eval.py cath|scope|dev"""
import sys, json, os; W = "/home/noahh/frontier_testbed/zerop_master"; B = sys.argv[1]; SH = "/dev/shm/zerop_master"; O = W + "/e_review/nm/e25/"
if B == "cath":
    sys.path.insert(0, W + "/h_cath/scripts"); import zeval as Z; E = Z.cath_evaluator("q1000"); D = SH + "/h_cath/runs/"
    ref = {"Foldseek-GPU default": D + "fsgpu_default_cath.tsv", "Foldseek-GPU all": D + "fsgpu_maxall_einf_cath.tsv", "zerop v2": SH + "/v2/v2_cath_all_diag_r3d.tsv", "vector": D + "fe3_cath_k1000_sx0.5_cs0.5k50_g35_tmf.tsv"}
else:
    sys.path.insert(0, W + "/bin"); import zeval as Z; E = Z.scope_evaluator("dev" if B == "dev" else "test"); D = SH + "/fs_scope/"
    ref = {"Foldseek-GPU default": D + "fsgpu_default_einf_scope.tsv", "Foldseek-GPU all": D + "fsgpu_maxall_einf_scope.tsv", "zerop v2": SH + "/v2/v2_scope_diag_r3d_r1.tsv", "vector": SH + "/runs/fe6_all_k1000_m2_g35_tmf_r1.tsv"}
b = "cath" if B == "cath" else "scope"; T = {f"{K} {m}": O + f"{b}_{K}_{m}.tsv" for K in (10000, 1000) for m in ("dp", "fast", "string")}; T.update({k: v for k, v in ref.items() if os.path.exists(v)}); print("missing", [k for k, v in ref.items() if not os.path.exists(v)])
for x in sys.argv[2:]: T[x.split("=")[0]] = x.split("=")[1]
LV = ("family", "superfamily", "fold"); R = {k: E.eval_tsv(p) for k, p in T.items()}; res = {}
for k, r in R.items():
    res[k] = {lv: E.bootstrap_ci(r, "excl", lv) for lv in LV}; print("%-22s" % k, "  ".join("%.3f [%.3f, %.3f]" % res[k][lv] for lv in LV), flush=True)
for k in R:
    if k == "10000 dp": continue
    res["10000 dp - " + k] = {lv: E.paired_bootstrap(R["10000 dp"], R[k], "excl", lv) for lv in LV}; print("  dp minus %-22s" % k, "  ".join("%+.3f [%+.3f, %+.3f]" % res["10000 dp - " + k][lv] for lv in LV), flush=True)
for k in R:
    if k == "family" or "family" not in R: continue
    res["family - " + k] = {lv: E.paired_bootstrap(R["family"], R[k], "excl", lv) for lv in LV}; print("  family minus %-22s" % k, "  ".join("%+.3f [%+.3f, %+.3f]" % res["family - " + k][lv] for lv in LV), flush=True)
json.dump(res, open(O + f"eval_{B}.json", "w"), indent=1)
