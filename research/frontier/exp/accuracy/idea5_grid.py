"""Idea 1/5 grid: score = s1d * (lddt*tm)^e / Lq^g (Lq-normalisation is per-query monotone -> ROC5 unchanged).
Tune (e,g) on half A by mean sens@FDR(1,5,10) with ROC5-sf no worse than stock-0.003; report on half B."""
import numpy as np, common as C
d = C.load_run("runs/sub"); q, t = d["q"], d["t"]; A = C.HALF[q] == "A"; B = ~A
s1d = np.clip(d["s1d"], 0, None); LT = np.clip(d["lddt"], 0, None) * np.clip(d["tm"], 0, None)
res = {}
for e in (0.5, 0.75, 1.0, 1.5):
    for g in (0, 0.25, 0.5, 0.75):
        for lnorm in ("lq", "lmin", "lgeo"):
            if g == 0 and lnorm != "lq": continue
            Ln = {"lq": d["lq"], "lmin": np.minimum(d["lq"], d["lt"]), "lgeo": np.sqrt(d["lq"] * d["lt"])}[lnorm]
            sc = np.where(d["s1d"] > 0, s1d * LT ** e, 0) / Ln ** g
            a = C.vec(C.evaluate(q, t, sc, A)); b = C.vec(C.evaluate(q, t, sc, B)); res[(e, g, lnorm)] = (a, b)
            print("e=%.2f g=%.2f %-5s A %s | B %s" % (e, g, lnorm, " ".join("%.3f" % x for x in a), " ".join("%.3f" % x for x in b)), flush=True)
st = res[(0.5, 0, "lq")][0]
ok = [k for k in res if res[k][0][1] >= st[1] - 0.003]
best = max(ok, key=lambda k: res[k][0][3:].mean())
print("chosen on A:", best, "A", res[best][0].round(3), "B", res[best][1].round(3), "stock B", res[(0.5, 0, 'lq')][1].round(3))
