"""Information content of code strings (bits/residue), held-out estimates.

Estimator: interpolated Dirichlet back-off (a static context model such as an arithmetic coder would use).
  p_0(s) = (c(s) + 0.5) / (N + 0.5 K)
  p_k(s | ctx_k) = (c(ctx_k, s) + b * p_{k-1}(s | ctx_{k-1})) / (c(ctx_k) + b)
Counts from residues of one half of the superfamilies, code length measured on the other half, then the
halves are swapped and the two code lengths averaged (2-fold, superfamily split = no shared families).
b is chosen from {0.5, 2, 8, 32} per level (4 values; negligible selection bias on ~1M test residues).
Contexts: previous residue(s) in the same domain; at domain start a BOS sentinel symbol.
"""
import sys, json
import numpy as np
from alpha import S, EXP
from fit_codebooks import split_halves, CB

BETAS = (0.5, 2.0, 8.0, 32.0)


def shift(x, k, bos):
    """x shifted by k within domains (x[i-k]), BOS where i-k is in a previous domain."""
    s = S(); y = np.full_like(x, bos); y[k:] = x[:-k]
    pos = np.arange(len(x)) - s.off[s.dom]
    y[pos < k] = bos
    return y


def _counts(keys):
    u, c = np.unique(keys, return_counts=True); return u, c


def _lookup(u, c, q):
    i = np.searchsorted(u, q); i = np.minimum(i, len(u) - 1); hit = u[i] == q
    return np.where(hit, c[i], 0)


def cond_bits(target, K, ctxs, train, test):
    """Mean bits/res of target[test] under a back-off chain over context arrays ctxs (list of (array, size)),
    each level adding one more context array. Returns list of bits for levels 0..len(ctxs)."""
    t = target.astype(np.int64)
    N = train.sum(); c0 = np.bincount(t[train], minlength=K)
    p = (c0[t[test]] + 0.5) / (N + 0.5 * K)
    out = [float(-np.log2(p).mean())]
    key_c = np.zeros(len(t), np.int64)
    for arr, size in ctxs:
        key_c = key_c * size + arr.astype(np.int64)
        key_cs = key_c * K + t
        uc, cc = _counts(key_c[train]); us, cs = _counts(key_cs[train])
        nc = _lookup(uc, cc, key_c[test]); ns = _lookup(us, cs, key_cs[test])
        best = None
        for b in BETAS:
            pb = (ns + b * p) / (nc + b); bits = -np.log2(pb).mean()
            if best is None or bits < best[0]:
                best = (bits, pb)
        p = best[1]; out.append(float(best[0]))
    return out


def cv_bits(target, K, ctxs):
    s = S(); A = split_halves()[s.dom]
    r1 = cond_bits(target, K, ctxs, A, ~A); r2 = cond_bits(target, K, ctxs, ~A, A)
    nA, nB = (~A).sum(), A.sum()    # weight by test sizes
    return [(a * nA + b * nB) / (nA + nB) for a, b in zip(r1, r2)]


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"


def aa_index():
    s = S(); lut = np.full(256, 20, np.int64)
    for i, ch in enumerate(AA_ORDER):
        lut[ord(ch)] = i
    return lut[s.aa]


def symbol_streams(codes):
    """Single-symbol view of an (Nres, m) code array: returns list of (sub-stream, K)."""
    out = []
    for j in range(codes.shape[1]):
        c = codes[:, j].astype(np.int64)
        if c.min() < 0:
            c = c + 1     # invalid -> 0
        out.append((c, int(c.max()) + 1))
    return out


def rate_report(name, which="all"):
    z = np.load(CB / f"{name}.{which}.npz"); codes = z["codes"]
    st = symbol_streams(codes); a = aa_index(); KA = 21
    a1, a2 = shift(a, 1, 21), shift(a, 2, 21)
    r = {"name": name}
    # amino acids alone
    r["aa"] = cv_bits(a, KA, [(a1, 22), (a2, 22)])
    tot_c, tot_c_given_a, tot_a_given_c = [0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    prev_cur = []   # current-residue earlier sub-codes (for PQ/RVQ)
    for j, (c, K) in enumerate(st):
        c1, c2 = shift(c, 1, K), shift(c, 2, K)
        extra = [(pc, Kp) for pc, Kp in prev_cur]
        # code alone: order0, +prev, +prev2  (earlier subcodes of the same residue added first)
        h = cv_bits(c, K, extra + [(c1, K + 1), (c2, K + 1)])
        e = len(extra); hh = [h[e], h[e + 1], h[e + 2]]   # joint order-0 (chain rule), +prev, +prev2
        r[f"code{j}"] = h
        # code given aa: (), a, a+c1, a+c1+c2
        g = cv_bits(c, K, extra + [(a, KA), (c1, K + 1), (c2, K + 1)])
        r[f"code{j}|aa"] = g
        for k in range(3):
            tot_c[k] += hh[k]
        gg = [g[e], g[e + 1], g[e + 2], g[e + 3]]
        for k in range(4):
            tot_c_given_a[k] += gg[k]
        prev_cur.append((c, K))
    # aa given full code tuple (+ previous aa)
    ctx_codes = [(c, K) for c, K in st]
    ga = cv_bits(a, KA, ctx_codes + [(a1, 22), (a2, 22)])
    r["aa|code"] = ga
    m = len(st)
    r["summary"] = {
        "log2K_total": float(sum(np.log2(K) for _, K in st)),
        "code_H0": tot_c[0], "code_H1": tot_c[1], "code_H2": tot_c[2],
        "aa_H0": r["aa"][0], "aa_H2": r["aa"][2],
        "code_given_aa_H0ctx": tot_c_given_a[1], "code_given_aa_H2ctx": tot_c_given_a[3],
        "aa_given_code": ga[m], "aa_given_code_prev2aa": ga[m + 2],
    }
    sm = r["summary"]
    sm["joint_best"] = min(sm["code_H2"] + sm["aa_given_code_prev2aa"], sm["aa_H2"] + sm["code_given_aa_H2ctx"])
    sm["separate"] = sm["code_H2"] + sm["aa_H2"]
    return r


if __name__ == "__main__":
    which = sys.argv[1]; allr = {}
    outp = EXP / f"rates.{which}.json"
    if outp.exists():
        allr = json.loads(outp.read_text())
    for nm in sys.argv[2:]:
        r = rate_report(nm, which); allr[nm] = r
        print(nm, json.dumps({k: round(v, 3) for k, v in r["summary"].items()}), flush=True)
        outp.write_text(json.dumps(allr, indent=1))
