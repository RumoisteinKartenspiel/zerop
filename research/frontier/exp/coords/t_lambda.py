"""RD exploration on held-out half B (model trained on half A): delta x kappa, greedy vs beam."""
import evallib as E
import sys, time, json
import numpy as np
import codec as C
s = E.S(); N = len(s.names)
segs = [s.seg[s.off[i]:s.off[i + 1]] for i in range(N)]
pk = C.pack(s.ca, segs, s.seq)
pa = C.subset(pk, np.arange(0, N, 2)); pb = C.subset(pk, np.arange(1, N, 2))
out = []
for spec in sys.argv[1:]:
    d, kap, beam = spec.split(":"); d = float(d); kap = float(kap); beam = int(beam)
    Q = C.SphQ(d); lam = kap * d * d
    t = time.time(); m = C.train(pa, Q, lam, density=True, beta=(20., 20.), sigma=1.5)
    e = C.encode(pb, Q, m, lam) if beam <= 1 else C.encode_beam(pb, Q, m, lam, B=beam)
    r = C.summarize(pb, e); r.update(delta=d, kappa=kap, beam=beam, sec=time.time() - t)
    print("d=%.2f k=%.2f B=%d  bpr %.3f (sym %.3f r %.3f)  rmsd %.3f p99 %.3f max %.2f  %.0fs" % (
        d, kap, beam, r["bpr"], r["bpr_sym"], r["bpr_r"], r["rmsd"], r["p99dev"], r["maxdev"], r["sec"]), flush=True)
    out.append(r)
with open("results/t_lambda_%d.json" % int(time.time()), "w") as f:
    json.dump(out, f, indent=1)
