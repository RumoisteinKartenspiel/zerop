"""ranking variants: ROC5 on scope dev / test / cath. usage: modes_eval.py dev|scope|cath MODE..."""
import sys; W = "/home/noahh/frontier_testbed/zerop_master"; B = sys.argv[1]
if B == "cath": sys.path.insert(0, W + "/h_cath/scripts"); import zeval as Z; E = Z.cath_evaluator("q1000")
else: sys.path.insert(0, W + "/bin"); import zeval as Z; E = Z.scope_evaluator("dev" if B == "dev" else "test")
for a in ("dp", "fast"):
    for m in sys.argv[2:]:
        r = E.eval_tsv(f"/dev/shm/zerop_master/e25_{'cath' if B == 'cath' else 'scope'}/m_{a}.{m}.tsv"); s = r["summary"]["excl"]; print(B, a, "%-5s" % m, " ".join("%.3f" % s[l]["roc5"] for l in ("family", "superfamily", "fold")), flush=True)
