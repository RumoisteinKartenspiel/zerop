"""Gap costs and ranking scores of laln on SCOPe40 (queries: unseen development folds). Needs l17_s40.py CODE first.
usage: l16_tune.py STEP THREADS PROFILE[@CODE]:SHIFT:OPEN:EXTEND ...  (STEP 4 = every fourth query)"""
import sys, os, subprocess, json, numpy as np
D = "/dev/shm/zerop_master/dev/"; B = D + "big/"; step, th = int(sys.argv[1]), sys.argv[2]; R = sorted((int(i), n) for i, n in np.load(B + "rows.npy", allow_pickle=True)); rid = np.array([i for i, _ in R]); nm = [n for _, n in R]; pos = {n: k for k, n in enumerate(nm)}; lab = dict(l.split() for l in open("/home/noahh/frontier_testbed/data/prep/lookup.tsv")); QN = [l.strip() for l in open(D + "val.names")][::step]; off = np.fromfile(B + "db.off", "<u8").astype(np.int64); Ln = (off[rid + 1] - off[rid]).astype(float)
C = np.array([lab[n] for n in nm]); lv = [C] + [np.array([c.rsplit(".", k)[0] for c in C]) for k in (1, 2)]; T = np.dtype([("q", "<u4"), ("t", "<u4"), ("s", "<f4"), ("a", "<f4"), ("b", "<f4"), ("l1", "<f4"), ("l2", "<f4"), ("n1", "<u2"), ("n2", "<u2")])
K = [pos[q] for q in QN]; TP = [[(lv[0] == C[k]) & (np.arange(len(C)) != k), (lv[1] == lv[1][k]) & (C != C[k]), (lv[2] == lv[2][k]) & (lv[1] != lv[1][k])] for k in K]; FP = [lv[2] != lv[2][k] for k in K]
def roc(S):
    o = np.full((len(K), 6), np.nan)
    for z, k in enumerate(K):
        s = S[z].copy(); s[k] = -np.inf; f = np.sort(s[FP[z]])[::-1]
        for j, t in enumerate(TP[z]):
            if t.any(): o[z, j] = (s[t] > f[0]).mean(); o[z, 3 + j] = (s[t] > f[4]).mean()
    return o
def line(n, S): m = np.nanmean(roc(S), 0); print(f"{n:52s} 1st {m[0]:.3f} {m[1]:.3f} {m[2]:.3f} | 5th {m[3]:.3f} {m[4]:.3f} {m[5]:.3f} | sum {m.sum():.3f}", flush=True); return m.sum()
def scores(a):
    n = len(C); q = len(K); M = {k: np.zeros((q, n)) for k in ("s", "a", "b", "l1", "l2", "n1", "n2")}; z = np.repeat(np.arange(q), n - 1); t = a["t"]; assert len(a) == len(z)
    for k in M: M[k][z, t] = a[k]
    Lq = Ln[K][:, None]; s, tq, tt, l1, l2 = (np.maximum(M[k], 0) for k in ("s", "a", "b", "l1", "l2")); mn, me = np.minimum(tq, tt), (tq + tt) / 2; gm = np.sqrt(tq * tt); u = s / np.sqrt(np.maximum(Lq, Ln)); g = s / np.sqrt(Lq * Ln)
    l = np.maximum(l2, 1e-6); O = {"sw": s, "TM mean": me + 1e-9 * s, "TM query": tq + 1e-9 * s}
    for p in (.5, .75, 1.):
        for w in (0, .25, .5):
            for d in (.5, 1., 1.5): O[f"sw^{p} TMmean^{1 - w} TMq^{w} lddt^{d}"] = s ** p * me ** (1 - w) * tq ** w * l ** d
    return O
if __name__ == "__main__":
    print("queries", len(K)); V = np.full((len(K), len(C)), -1e9); qi = {q: z for z, q in enumerate(QN)}
    for l in open(D + "v2/scope_on_10000.tsv"):
        p = l.split("\t", 3); z = qi.get(p[0].replace(".pdb", "")); t = pos.get(p[1].replace(".pdb", ""))
        if z is not None and t is not None: V[z, t] = float(p[2])
    line("zerop v2", V)
    for x in sys.argv[3:]:
        pr, sh, go, ge = x.split(":"); o = B + f"t.{os.getpid()}.al"; c = pr.split("@")[1] if "@" in pr else "v_big"; pr = pr.split("@")[0]; two = "WL" in pr or not pr.endswith("_0_0"); subprocess.run([D + "laln", B + "s40." + c + ".u8", B + "s40.u16" if two else "-", B + "s40.off", B + "s40.ca", B + pr + ".prof", B + "s40.qrows.u32", B + "s40.all.out", "11211", o, th, sh, go, ge, str(step)], check=True, stdout=subprocess.DEVNULL); a = np.fromfile(o, T); os.remove(o)
        r = sorted(((np.nanmean(roc(S), 0), n) for n, S in scores(a).items()), key=lambda y: -y[0].sum()); w = {"sw": 0}
        for m, n in r[:4] + [y for y in r[4:] if y[1] in ("sw", "TM mean")]: print(f"{x:24s} {n:26s} 1st {m[0]:.3f} {m[1]:.3f} {m[2]:.3f} | 5th {m[3]:.3f} {m[4]:.3f} {m[5]:.3f} | sum {m.sum():.3f}", flush=True)
