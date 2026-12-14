"""Idea 2: neighbourhood (query-expansion / transitive) re-ranking using database-vs-database scores.
Needs runs/all (all 11,211 vs DB). Uses only DB-internal scores (no labels) at inference.
Tune (k, alpha, mode) on half-A subset queries, report on half-B subset queries."""
import sys, numpy as np, scipy.sparse as sp, common as C
d = C.load_run("runs/sub"); D = C.load_run("runs/all")
N = C.N
# DB graph: final (3D-rescored) score of entry i vs entry j for j in i's top-1000
rows = np.repeat(D["q"], D["t"].shape[1]); cols = D["t"].ravel(); val = np.clip(D["s"].ravel(), 0, None)
G = sp.csr_matrix((val, (rows, cols)), shape=(N, N))
top1 = np.asarray(G.max(1).todense()).ravel() + 1e-6
Gn = sp.diags(1 / top1) @ G            # row-normalised by each entry's best non-self hit
Gs = (Gn + Gn.T) * 0.5                  # symmetrised
q = d["q"]; t = d["t"]; s = d["s"]; A = C.HALF[q] == "A"; B = ~A
def row(name, sc):
    a, b = C.evaluate(q, t, sc, A), C.evaluate(q, t, sc, B)
    print("%-44s A %s | B %s" % (name, C.short(a), C.short(b)), flush=True); return C.vec(a), C.vec(b)
row("stock", s)
sn = np.clip(s, 0, None) / (s.max(1, keepdims=True) + 1e-6)
order = np.argsort(-s, 1)
def expand(Gm, k, alpha, wpow=1.0, R=1000):
    out = sn.copy()
    for i in range(len(q)):
        nb = t[i, order[i, :k]]; w = sn[i, order[i, :k]] ** wpow
        cand = t[i]
        sub = Gm[nb][:, cand].toarray()        # (k, 1000)
        extra = (w[:, None] * sub).sum(0) / (w.sum() + 1e-9)
        if R < 1000:
            mask = np.zeros(1000, bool); mask[order[i, :R]] = True; extra = extra * mask
        out[i] = sn[i] + alpha * extra
    return out
res = {}
for gname, Gm in (("Gn", Gn), ("Gs", Gs)):
    for k in (1, 3, 5, 10, 20):
        for alpha in (0.25, 0.5, 1.0, 2.0):
            res[(gname, k, alpha)] = row(f"{gname} k={k} a={alpha}", expand(Gm, k, alpha))
best = max(res, key=lambda key: res[key][0][1])
print("best on A (sf ROC5):", best, "B:", res[best][1])

# --- target-side hubness correction on the final score (per-entry scalar r_t, from the DB graph) ---
Gd = G.toarray() if N * N * 8 < 2e9 else None
srt = -np.sort(-np.asarray(Gd), 1)
for k in (1, 10, 50):
    r = srt[:, :k].mean(1) + 1e-6
    for beta in (0.25, 0.5, 1.0):
        row(f"s / r_t^{beta} (k={k})", np.clip(s, 0, None) / r[t] ** beta)
        row(f"s - {beta} r_t (k={k})", s - beta * r[t])
# --- reciprocal / symmetric score: needs s(t,q) = 1 extra alignment per reported hit ---
rev = Gd[t, q[:, None]]                       # 0 where q not in t's top-1000 (then fall back)
have = rev > 0
print("frac of hits with reverse score available", have.mean())
row("sym mean (fallback s)", np.where(have, 0.5 * (s + rev), s))
row("sym min (fallback s)", np.where(have, np.minimum(s, rev), s))
row("sym geo (fallback s)", np.where(have, np.sqrt(np.clip(s, 0, None) * rev), s))
