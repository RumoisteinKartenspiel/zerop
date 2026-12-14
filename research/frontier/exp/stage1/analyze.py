"""Collect cached top-5000 lists (codecs, zero-storage) and evaluate: recall vs stock top-1000 / top-100,
relevant-final recall and exact end-to-end accuracy (all-pairs table) of the top-1000 list (and top-300)."""
import json, sys, glob
import numpy as np
from common import *
from allpairs import e2e_table

gt = stock_top(1000); rel = rel_all_list()
out_path = EXP / "results_e2e.json"
out = json.loads(out_path.read_text()) if out_path.exists() else {}
pats = sys.argv[1:] or ["codec_half_*.npy", "zs_K256_*.npy"]
files = sorted(f for p in pats for f in glob.glob(str(CACHE / p)))
for f in files:
    name = Path(f).stem
    top = np.load(f)
    r = {"rec_top1000@1000": recall(top[:, :1000], gt), "rec_top100@100": recall(top[:, :100], gt[:, :100]),
         "rec_top100@300": recall(top[:, :300], gt[:, :100]), "rel@300": recall(top[:, :300], rel),
         "rel@1000": recall(top[:, :1000], rel)}
    for K in (1000, 300):
        m = e2e_table(top[:, :K])
        r[f"e2e{K}"] = {"roc5": [m[l]["roc5"] for l in ("family", "superfamily", "fold")],
                        "sens": [m["sens_at_fdr1"], m["sens_at_fdr5"], m["sens_at_fdr10"]]}
    out[name] = r
    e = r["e2e1000"]; e3 = r["e2e300"]
    print("%-40s rec1000 %.3f rec100@300 %.3f rel1000 %.3f | K=1000 ROC5 %.3f/%.3f/%.3f sens %.3f/%.3f/%.3f | K=300 %.3f/%.3f/%.3f" % (
        name, r["rec_top1000@1000"], r["rec_top100@300"], r["rel@1000"], *e["roc5"], *e["sens"], *e3["roc5"]), flush=True)
    out_path.write_text(json.dumps(out, indent=1))
