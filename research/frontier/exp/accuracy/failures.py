"""Failure analysis on the subset: where are superfamily/fold positives lost?"""
import numpy as np, common as C
d = C.load_run("runs/sub"); q = d["q"]; t = d["t"]; s = d["s"]
qq = q[:, None]
for lv, same, cnt in (("fam", C.FAM, C.cF), ("sf", C.SF, C.cS), ("fold", C.FOLD, C.cO)):
    pos = same[t] == same[qq]
    tot = (cnt[same[q]] - 1).sum(); inlist = pos.sum()
    print(f"{lv}: positives {tot}, in Stage-1 top-1000 {inlist} ({inlist/tot:.3f})")
# per hit: rank of positives vs 5th FP (the ROC5 window)
o = np.argsort(-s, 1, kind="stable"); ts = np.take_along_axis(t, o, 1); ss = np.take_along_axis(s, o, 1)
c = np.take_along_axis(d["cos"], o, 1); s1 = np.take_along_axis(d["s1d"], o, 1); L = np.take_along_axis(d["lddt"], o, 1); T = np.take_along_axis(d["tm"], o, 1)
fp = C.FOLD[ts] != C.FOLD[qq]; fpc = np.cumsum(fp, 1)
sfpos = (C.SF[ts] == C.SF[qq]) & (C.FAM[ts] != C.FAM[qq])
inwin = sfpos & (fpc < 5); outwin = sfpos & (fpc >= 5)
print("sf-level positives (not family) in list:", sfpos.sum(), "within 5-FP window", inwin.sum(), "after", outwin.sum())
print("median s1d / lddt / tm / cos for: sf-pos in window, sf-pos out of window, top-5 FPs")
fp5 = fp & (fpc <= 5)
for nm, m in (("in", inwin), ("out", outwin), ("fp5", fp5)):
    print(nm, *["%.3f" % np.median(x[m]) for x in (s1, L, T, c)], " frac s1d<=0 %.3f" % (s1[m] <= 0).mean())
# rank of missed sf-pos by Stage-1 cosine within the list
rc = np.argsort(np.argsort(-d["cos"], 1), 1); rc = np.take_along_axis(rc, o, 1)
print("missed sf-pos: Stage-1 rank quartiles", np.percentile(rc[outwin], [25, 50, 75]))
# would oracle 3D (TM-score only) rescue? how many out-of-window sf pos have higher tm than the 5th FP?
