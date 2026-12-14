"""Step 1: ground truth, cands-tsv reproduction of the baseline, and shortlist-size sweep."""
import json, os, sys
import numpy as np
from common import *

top = stock_top(1000)
rel = rel_list()
nrel = np.array([len(r) for r in rel])
print("relevant-final per query: mean %.1f median %d max %d; frac in stock top1000 %.4f" % (
    nrel.mean(), np.median(nrel), nrel.max(), recall(top, rel)))
for n in (1000, 500, 300, 100, 50, 20):
    print("stock top-%d: recall of relevant-final %.4f" % (n, recall(top[:, :n], rel)))
fam, sf, fold = labels(); qi = qidx()
# relevance split by level
for lvl, arr in (("fam", fam), ("sf", sf), ("fold", fold)):
    rr = [[t for t in r if arr[t] == arr[q]] for r, q in zip(rel, qi)]
    print(lvl, "relevant count %.1f" % np.mean([len(x) for x in rr]),
          " ".join("top%d=%.4f" % (n, recall(top[:, :n], rr)) for n in (1000, 300, 100, 50)))

res = {}
# (a) cands-tsv reproduction of the stock run
m = e2e("stock_cands1000", top); res["cands_stock_top1000"] = m; print("cands stock top1000:", short(m), flush=True)
# (b) engine's own Stage 1 at different topk
for k in (1000, 500, 300, 100, 50):
    tsv, sec = H.search(H.STOCK_DB, Path(os.environ["TMPDIR"]) / f"topk{k}.tsv", queries="sub", threads=4, topk=k)
    m = H.evaluate_tsv(tsv, "sub"); m["sec"] = sec; os.unlink(tsv)
    res[f"engine_topk{k}"] = m; print(f"engine topk {k}:", short(m), flush=True)
(EXP / "results_s1.json").write_text(json.dumps(res, indent=1))
