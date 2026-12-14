"""Held-out RD test for codec2 (predictor + beam). spec = delta:kappa:B:pred(0/1)[:o1][:aa]"""
import evallib as E
import sys, time, json
import numpy as np
import codec as C, codec2 as C2
s = E.S(); N = len(s.names)
segs = [s.seg[s.off[i]:s.off[i + 1]] for i in range(N)]
pk = C.pack(s.ca, segs, s.seq)
pa = C.subset(pk, np.arange(0, N, 2)); pb = C.subset(pk, np.arange(1, N, 2))
out = []
for spec in sys.argv[1:]:
    f = spec.split(":"); d, kap, B, up = float(f[0]), float(f[1]), int(f[2]), bool(int(f[3]))
    order = 1 if "o1" in f else 2; aa = "aa" in f
    mu = ([float(x[2:]) for x in f if x.startswith("mu")] or [0.0])[0]
    ecvq = ([int(x[1:]) for x in f if x.startswith("e") and x[1:].isdigit()] or [0])[0]
    Q = C.SphQ(d); lam = kap * d * d
    t = time.time(); m, pred = C2.train2(pa, Q, lam, order=order, aa=aa, use_pred=up, ecvq=ecvq)
    e = C2.encode2(pb, Q, m, lam, B, pred, mu=mu)
    r = C.summarize(pb, e); r.update(spec=spec, sec=time.time() - t)
    print("%-16s bpr %.3f (sym %.3f r %.3f brk %.3f start %.3f seg %.3f) bond %.3f rmsd %.3f p99 %.3f max %.2f %.0fs" % (
        spec, r["bpr"], r["bpr_sym"], r["bpr_r"], r["bpr_brk"], r["bpr_start"], r["bpr_segpos"], r["bond_err_rms"], r["rmsd"], r["p99dev"], r["maxdev"], r["sec"]), flush=True)
    out.append(r)
with open("results/t_pred_%d.json" % int(time.time()), "w") as fh:
    json.dump(out, fh, indent=1)
