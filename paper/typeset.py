"""PDFs of the search paper in Nature layout: pdf/paper.pdf, pdf/extended_data.pdf, pdf/supplement.pdf.
Text and numbers come from the executed notebooks and data/; this file only chooses columns, names and figures."""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

import natfmt as N
import render3d as R

RUNNING = "Article"
NAMES = {
    "this work": "This work",
    "this work, family ranking": "This work, family ranking",
    "this work, superposition only": "This work, superposition only",
    "this work, 10,000 candidates": "This work",
    "this work, family ranking, 10,000 candidates": "This work, family ranking",
    "Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf": "Foldseek-GPU without Cα, 10,000 candidates",
    "Foldseek-GPU without C-alpha, default": "Foldseek-GPU without Cα, default",
    "Foldseek-GPU, --max-seqs 10000 -e inf": "Foldseek-GPU, 10,000 candidates",
    "Foldseek-GPU, --max-seqs 10000": "Foldseek-GPU, 10,000 candidates",
    "Foldseek-GPU, -e inf": "Foldseek-GPU, −e inf",
    "Foldseek-GPU, default": "Foldseek-GPU, default",
}


def name(s):
    s = str(s)
    if s in NAMES:
        return NAMES[s]
    s = s.replace("--max-seqs 10000 -e inf", "10,000 candidates").replace("C-alpha", "Cα").replace("-e inf", "−e inf")
    s = s.replace("GPU + 3D, ", "").replace(", GPU + 3D", "")
    return s[0].upper() + s[1:] if s.startswith(("this", "embedding", "supervised", "exact", "lossy", "default", "the ", "vector")) else s


def named(df, *cols):
    df = df.copy()
    for c in cols:
        df[c] = df[c].map(name)
    return df


def num(df, digits, *cols):
    df = df.copy()
    for c in cols:
        df[c] = df[c].astype(object).map(N.fmt(digits))
    return df


def ours(r):
    return str(r.iloc[0]).startswith("This work")


# ------------------------------------------------------------------ figures
OURS, FSG, FSN, ZV2, VEC = N.VERMILLION, N.BLUE, N.SKY, N.PURPLE, "#8A8A8A"


def image(chains, size=(560, 560), **kw):
    return R.downsample(R.draw(chains, size, **kw))


def put(ax, im):
    ax.imshow(im, interpolation="antialiased"); ax.axis("off")


def tube(x, col, r=.45):
    p, rr, i = R.ribbon(x, plain=r); return p, rr, R.solid(col, len(p))


def cartoon(x, col, **kw):
    p, r, i = R.ribbon(x, **kw); return p, r, R.solid(col, len(p)) if isinstance(col, str) else col[i]


def fig_concept():
    z = np.load("data/fig_codec.npz"); w = "d3gdfa_"; ex, de = z["exact_" + w], z["0.45_" + w]; c = ex.mean(0); v = R.view(ex); ex, de = (ex - c) @ v, (de - c) @ v
    fig = plt.figure(figsize=(N.TWO_COL, 118 * N.MM)); fig.text(.008, .965, "a", fontsize=8, fontweight="bold")
    # a: three steps
    def box(x0, x1): ax = fig.add_axes([x0, .56, x1 - x0, .375]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); return ax
    A, B, C = box(.02, .32), box(.36, .64), box(.68, .99)
    for ax, t, s in ((A, "1  Scan and align strings", "scan of every entry, one letter per residue"), (B, "2  Unpack 10,000 coarse traces", "0.73 bytes per residue on disk"), (C, "3  Superpose and rank", "by TM-score, no fitted weight")):
        ax.text(.5, 1.0, t, ha="center", va="top", fontsize=7.5, fontweight="bold"); ax.text(.5, -.02, s, ha="center", va="bottom", fontsize=6.3)
    rng = np.random.default_rng(3); pal = ["#C9D6E2", "#DDE5EC", "#E9EEF2", "#B5C7D8"]; q = "DPVVVLVVVVVVLQPA"
    for r in range(8):
        y = .86 - r * .088; hit = r in (2, 5)
        for k in range(16):
            ch = q[k] if hit and rng.random() > .12 else "DVPLSQCAKN"[rng.integers(10)]; same = hit and ch == q[k]
            A.add_patch(Rectangle((.03 + k * .059, y - .035), .054, .07, fc=OURS if same else pal[(k * 7 + r * 3) % 4], lw=0, alpha=.9 if same else 1)); A.text(.057 + k * .059, y, ch, ha="center", va="center", fontsize=5.2, color="white" if same else "#5A6B7A", family="Liberation Mono")
    A.plot([.47, .5, .53], [.14] * 3, "o", color="#5A6B7A", ms=1.5)
    e = np.load("data/fig_examples.npz")
    for k, (n, x) in enumerate(((n_, z["2.0_" + n_] if 0 else z["0.45_" + n_]) for n_ in ("d1a04a2", "d12asa_", "d3gdfa_"))):
        x = (x - x.mean(0)) @ R.view(x); a = B.inset_axes([k * .33, .2, .34, .62]); put(a, image([tube(x, ["#8FA9BF", "#A9BFA4", "#C7A97F"][k], .5)], (300, 400)))
    i = 2; x, t = e[f"q{i}"], e[f"t{i}"]; c = x.mean(0); v2 = R.view(x); a = C.inset_axes([.0, .09, 1, .84]); put(a, image([cartoon((x - c) @ v2, "#6C7A86"), cartoon((t - c) @ v2, OURS)], (900, 620)))
    for x0 in (.325, .645): fig.add_artist(FancyArrowPatch((x0, .75), (x0 + .03, .75), transform=fig.transFigure, arrowstyle="-|>", lw=1.1, color=N.BLACK, mutation_scale=9))
    # b: original and stored trace
    fig.text(.008, .495, "b", fontsize=8, fontweight="bold"); a = fig.add_axes([.0, .03, .31, .45]); put(a, image([tube(ex, "#9AA3AB", .5), tube(de, OURS, .3)], (800, 800), fog=.45))
    i0 = 170; sel = slice(i0, i0 + 15); m = ex[sel].mean(0); v3 = R.view(ex[sel]); a = fig.add_axes([.31, .125, .15, .3]); put(a, image([tube((ex[sel] - m) @ v3, "#9AA3AB", .22), tube((de[sel] - m) @ v3, OURS, .15)], (520, 620), fog=.25))
    for sp in (): pass
    fig.text(.385, .445, "15 residues, enlarged", ha="center", fontsize=6.3)
    for y, col, t in ((.085, "#9AA3AB", "original coordinates"), (.055, OURS, "stored trace, error 0.23 Å")): fig.add_artist(plt.Line2D([.305, .325], [y, y], lw=2.2, color=col)); fig.text(.333, y, t, va="center", fontsize=6.3)
    # c: bytes
    d = pd.read_csv("data/nm_bytes.csv").set_index("component"); col = {"this work": "This work", "Foldseek-GPU without C-alpha": "Foldseek-GPU\nwithout Cα", "Foldseek-GPU": "Foldseek-GPU", "zerop v2": "zerop v2"}
    parts = [("C-alpha coordinates", "Coordinates", OURS), ("first-stage index", "Search index", N.PURPLE), ("amino acids", "Amino acids", N.BLUE), ("3Di string", "3Di string", N.SKY), ("names, offsets, headers", "Names, offsets", "#C9C9C9")]
    ax = fig.add_axes([.575, .125, .375, .34]); left = np.zeros(4)
    for k, l, cc in parts:
        h = d.loc[k, list(col)].astype(float).fillna(0).values; ax.barh(range(4), h, left=left, color=cc, height=.62, label=l, edgecolor="white", lw=.6); left += h
    for y, (t, tb) in enumerate(zip(d.loc["total", list(col)].astype(float), d.loc["total at 1 billion entries (TB)", list(col)])): ax.text(t + .25, y, f"{t:.2f} B  ·  {float(tb):.2f} TB", va="center", fontsize=6.5, fontweight="bold" if y == 0 else "normal")
    ax.set_yticks(range(4), col.values()); ax.get_yticklabels()[0].set_fontweight("bold"); ax.invert_yaxis(); ax.set_xlim(0, 24); ax.set_xticks([0, 5, 10, 15]); ax.set_xlabel("Bytes per residue on disk  ·  terabytes for a billion structures", x=.4); ax.legend(loc="lower center", bbox_to_anchor=(.38, 1.0), ncol=5, columnspacing=.8, handlelength=.8, handletextpad=.35)
    fig.text(.475, .495, "c", fontsize=8, fontweight="bold")
    return N.svg(fig)


def fig_rate():
    """accuracy against the size of the trace"""
    d = pd.read_csv("data/nm_rate_curve.csv"); d["b"] = d["bytes per residue"].astype(float); z = np.load("data/fig_codec.npz"); base = pd.read_csv("data/nm_lists.csv").set_index("method").loc["Foldseek-GPU, --max-seqs 10000 -e inf"]
    fig = plt.figure(figsize=(N.TWO_COL, 84 * N.MM)); g = fig.add_gridspec(1, 2, left=.065, right=.655, top=.9, bottom=.14, wspace=.34)
    for k, (c, t, ref) in enumerate((("set A P@1,000", "Precision among 1,000 hits", "P@1000"), ("set A neighbours in top 100", "100 nearest neighbours in the first 100 hits", "neighbours in top 100"))):
        ax = fig.add_subplot(g[k]); s = d[d["coding step (A)"] != "exact"].sort_values("b"); e = d[d["coding step (A)"] == "exact"].iloc[0]; ax.axhline(float(base[ref]), color=FSG, lw=1, ls="--"); ax.axhline(e[c], color="#999", lw=.8)
        ax.plot(s.b, s[c], "-o", color=OURS, lw=1.5, ms=4.5)
        if k == 0: o = d[d["coding step (A)"] != "exact"].sort_values("b"); ax.plot(o.b, o["set B P@1,000"], "-o", color=OURS, lw=1, ms=3.5, mfc="white", alpha=.9)
        u = s[s["coding step (A)"] == "0.45"].iloc[0]; ax.plot(u.b, u[c], "o", ms=9, mfc="none", mec=N.BLACK, mew=.9)
        ax.text(1.0, float(base[ref]) - .008, "Foldseek-GPU, full coordinates", ha="right", va="top", fontsize=6.2, color=N.BLACK, transform=ax.get_yaxis_transform()); ax.text(1.0, e[c] + (.03 if k else -.006), "this ranking, original coordinates", ha="right", va="bottom" if k else "top", fontsize=6.2, transform=ax.get_yaxis_transform())
        ax.set_xlabel("Size of the trace (bytes per residue)"); ax.set_ylabel(t); ax.set_ylim(.4 if k else .6, .85); ax.set_xlim(.3, 1.0); N.panel(ax, "ab"[k])
    w = "d1a04a2"; x = z["exact_" + w]; c = x.mean(0); v = R.view(x)
    for i, st in enumerate(("0.45", "1.0", "2.0")):
        r = d[d["coding step (A)"] == st].iloc[0]; a = fig.add_axes([.69, .64 - i * .31, .17, .29]); y = z[f"{st}_{w}"]; put(a, image([tube((x - c) @ v, "#A7AFB6", .5), tube((y - c) @ v, OURS, .32)], (560, 480), fog=.4))
        fig.text(.865, .80 - i * .31, f"{r.b:.2f} bytes", fontsize=7, fontweight="bold"); fig.text(.865, .765 - i * .31, f"error {float(r['error (A r.m.s.)']):.2f} Å", fontsize=6.5)
    fig.text(.675, .925, "c", fontsize=8, fontweight="bold"); return N.svg(fig)


def ci(s):
    m = re.findall(r"[+\-−]?[\d.]+", str(s).replace("−", "-")); return [float(x) for x in m[:3]]


def fig_accuracy():
    d = pd.read_csv("data/fig_recall_curve.csv"); fig, axs = plt.subplots(1, 3, figsize=(N.TWO_COL, 74 * N.MM), gridspec_kw=dict(width_ratios=[1.15, 1, 1.05])); a, b, c = axs
    for m, col, ls, l in (("This work", OURS, "-", "This work"), ("Foldseek-GPU, 10,000 candidates", FSG, "-", "Foldseek-GPU, 10,000 candidates"), ("Foldseek-GPU, default", FSG, ":", "Foldseek-GPU, default"), ("zerop v2, 10,000 candidates", ZV2, "-", "zerop v2, 10,000 candidates"), ("zerop v2, 1,000 candidates", ZV2, ":", "zerop v2, default")):
        g = d[d.method == m]; a.plot(g.k, 100 * g.iloc[:, 2], color=col, ls=ls, lw=1.9 if m == "This work" else 1.2, label=l)
    a.axvline(100, color="#bbb", lw=.6, zorder=0); a.plot(d[d.method == "This work"].k, [min(k, 100) for k in d[d.method == "This work"].k], color="#999", lw=.6, ls="--"); a.text(13, 25, "perfect list", fontsize=6, rotation=47, color="#666", ha="center")
    a.set_xscale("log"); a.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"]); a.set_ylim(0, 100); a.set_xlim(3, 1000); a.set_xlabel("Hits inspected"); a.set_ylabel("100 nearest neighbours found (%)"); h_ = a.get_legend_handles_labels()
    p = pd.read_csv("data/fig_perquery.csv"); x, y = 100 * p["neighbours in first 100: Foldseek-GPU, 10,000 candidates"], 100 * p["neighbours in first 100: This work"]; r = np.random.default_rng(0)
    b.plot([0, 100], [0, 100], color="#999", lw=.6); b.plot(x + r.uniform(-.6, .6, len(x)), y + r.uniform(-.6, .6, len(x)), "o", color=OURS, ms=2.8, alpha=.55, mec="none"); b.set_xlim(0, 101); b.set_ylim(0, 101); b.set_aspect("equal"); b.set_xlabel("Foldseek-GPU (%)"); b.set_ylabel("This work (%)"); b.set_title("Neighbours in the first 100 hits", pad=13)
    b.text(.5, 1.03, f"more for {(y > x).sum()} of {len(x)} queries, fewer for {(y < x).sum()}", transform=b.transAxes, ha="center", fontsize=6.3)
    for i, (l, v) in enumerate(FOREST):
        m, lo, hi = v; c.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=OURS, ms=4.5, capsize=0, lw=1.3)
    c.axvline(0, color=N.BLACK, lw=.6); c.set_yticks(range(len(FOREST)), [f[0] for f in FOREST]); c.invert_yaxis(); c.set_xlabel("This work minus other, precision\namong 1,000 hits (95% interval)"); c.set_xlim(-.05, .11)
    for ax, l, dx in ((a, "a", -28), (b, "b", -28), (c, "c", -76)): N.panel(ax, l, dx=dx)
    fig.legend(*h_, loc="upper center", ncol=5, columnspacing=1.2); fig.tight_layout(rect=(0, 0, 1, .94), w_pad=1.2); return N.svg(fig)


D_ = pd.read_csv("data/nm_diff.csv")
def _d(q, m): r = D_[(D_.iloc[:, 0] == q) & (D_.iloc[:, 1] == m)]; return ci(r.iloc[0, 3])
S_, T_ = "Foldseek-GPU, --max-seqs 10000 -e inf", "zerop v2, GPU + 3D, 10,000 candidates"
def _af(q):
    j = json.load(open("data/fig_af50.json"))[q]; return j
FOREST = [("Foldseek-GPU\n7.5 million", _d("Table 1", S_)), ("Foldseek-GPU\nsecond query set", _d("held-out", S_)), ("Foldseek-GPU\n43 million", _af("A")), ("Foldseek-GPU\n43 million, second set", _af("B")), ("zerop v2\n7.5 million", _d("Table 1", T_)), ("zerop v2\nsecond query set", _d("held-out", T_))]


def fig_examples():
    z = np.load("data/fig_examples.npz"); M = json.load(open("data/fig_examples.json")); fig = plt.figure(figsize=(N.TWO_COL, 74 * N.MM))
    for i, m in enumerate(M):
        x, t = z[f"q{i}"], z[f"t{i}"]; c = x.mean(0); v = R.view(x); xs, ts = (x - c) @ v, (t - c) @ v; near = np.zeros(len(t), bool); near[z[f"m{i}"].min():z[f"m{i}"].max() + 1] = True; col = np.array([R.solid(OURS, 1)[0] if n else R.solid("#F3D9C8", 1)[0] for n in near])
        lo, hi = xs.min(0) - 9, xs.max(0) + 9; keep = near | ((ts > lo) & (ts < hi)).all(1); ss = R.secondary(ts); ts2 = np.where(keep[:, None], ts, np.nan); idx = np.flatnonzero(keep)
        a = fig.add_axes([.01 + i * .33, .2, .32, .72]); put(a, image([cartoon(xs, "#6C7A86"), cartoon(ts[idx], col[idx], ss=ss[idx])], (900, 900), fog=.5))
        fs = f"rank {m['rank_foldseek']:,}" if m["rank_foldseek"] else "not listed"
        fig.text(.17 + i * .33, .165, f"{m['target'].split('-')[1]}", ha="center", fontsize=7, fontweight="bold"); fig.text(.17 + i * .33, .125, f"TM-score {m['tm']:.2f}, {100 * m['identity']:.0f}% identical residues", ha="center", fontsize=6.3)
        fig.text(.17 + i * .33, .085, f"this work: rank {m['rank_this_work']}    Foldseek-GPU: {fs}", ha="center", fontsize=6.3); fig.text(.012 + i * .33, .94, "abc"[i], fontsize=8, fontweight="bold")
    return N.svg(fig)


_v = pd.read_csv("data/fig_domain_vectors.csv").set_index("first stage")["neighbours among 10,000 candidates"]
DOMVEC = [(k, x, OURS if k == "3Di letters" else VEC) for k, x in _v.items()]


def fig_firststage():
    d = pd.read_csv("data/nm_ceiling.csv"); d.columns = ["m", "k", "s"]; fig, axs = plt.subplots(1, 2, figsize=(130 * N.MM, 62 * N.MM), gridspec_kw=dict(width_ratios=[1.25, 1])); a, b = axs
    for key, lab, col, ls, mk in (("3Di scan (Foldseek-GPU prefilter)", "One letter per residue", OURS, "-", "o"), ("embedding, full vectors, supervised metric", "One vector per chain, supervised", VEC, "-", "s"), ("embedding, full vectors", "One vector per chain", VEC, "--", "^")):
        g = d[(d.m == key) & (d.k <= 50000)].sort_values("k"); a.plot(g.k, 100 * g.s, color=col, ls=ls, marker=mk, ms=4, lw=1.5, label=lab)
    a.set_xscale("log"); a.set_ylim(0, 100); a.set_xticks([1000, 10000, 50000], ["1,000", "10,000", "50,000"]); a.minorticks_off(); a.set_xlabel("Candidates kept (of 7.5 million)"); a.set_ylabel("100 nearest neighbours among them (%)"); a.legend(loc="lower right", fontsize=5.8, bbox_to_anchor=(1.02, 0))
    for i, (l, v, col) in enumerate(DOMVEC): v = round(100 * v); b.barh(i, v, color=col, height=.6); b.text(v + 1.5, i, str(v), va="center", fontsize=7)
    b.set_yticks(range(4), ["Vector per chain", "+ vectors of\nequal pieces", "+ vectors of\ndomains", "3Di letters"]); b.invert_yaxis(); b.set_xlim(0, 100); b.set_xlabel("Neighbours among 10,000 candidates (%)")
    N.panel(a, "a"); N.panel(b, "b", dx=-50); fig.tight_layout(w_pad=2); return N.svg(fig)


LEGENDS = {
    "Fig. 1": "a, The three steps of the search. The letters are an illustration; the traces and the superposition are real structures. b, Original Cα coordinates of a SCOPe domain (d3gdfa_, 267 residues) and the same trace after coding "
              "with 0.73 bytes per residue, superposed. c, Bytes per residue on disk at 7.5 million entries, and the size of a database of a billion structures. The search index of Foldseek-GPU is its 3Di string, uncompressed. Values: Extended Data Table 4a.",
    "Fig. 2": "a, Precision among the first 1,000 hits for traces coded with different steps. Filled, the 300 queries of Table 1; open, the second set of 300 queries. b, Share of the 100 nearest neighbours in the first 100 hits. "
              "Circled, the trace used in this work. Dashed line, Foldseek-GPU with full coordinates and as many candidates; grey line, our ranking with the original coordinates (both for the queries of Table 1). c, One domain (d1a04a2) at three sizes of the trace "
              "(orange) on the original (grey). Errors: root mean square over 2.8 million entries. Values: Extended Data Table 4b.",
    "Fig. 3": "a, Share of the 100 structures most similar to the query (TM-align) among the first hits, mean over 300 queries at 7.5 million entries. Dashed, a list that starts with these 100. b, The share in the first 100 hits for every query, against Foldseek-GPU with "
              "coordinates and 10,000 candidates. c, Paired difference in precision at 7.5 and 43 million entries, all tools with 10,000 candidates; 95% intervals over folds. At 43 million, Foldseek's list was made by realigning the candidates of our scan with coordinates on the CPU; zerop v2 could not be run.",
    "Fig. 4": "Query domains (grey) and one of their 100 nearest neighbours in the database (orange; pale, parts outside the aligned region, cut at the edge of the query). Chosen by a rule: the queries from three SCOPe classes with the largest gain over "
              "Foldseek-GPU in neighbours among the first 100 hits, and for each the neighbour in our first 100 that Foldseek-GPU, with coordinates and 10,000 candidates, ranks lowest, among those with a TM-score of at least 0.7. a, d3k2aa_. b, d1jqba1. c, d1k2wa_. TM-score normalised by the query.",
    "Fig. 5": "a, Share of the 100 nearest neighbours among the candidates that a first stage passes on, 300 queries at 7.5 million entries; an upper limit for the whole search. Vectors are uncompressed. b, The same for 10,000 candidates when "
              "vectors of parts of the chain are added to the vector of the chain. All values of a: Extended Data Table 5b.",
}


# ------------------------------------------------------------------ main text
def main_items():
    t = N.tables("paper.ipynb")[-1]
    t = num(num(num(named(t, "method"), 2, "B/residue", "TB at 1 billion"), 3, *t.columns[4:]), 0, "ms/query")
    titles = {"Fig. 1": ("A search built from little data", fig_concept), "Fig. 2": ("How much of the coordinates a ranking needs", fig_rate), "Fig. 3": ("The structures most similar to the query come first", fig_accuracy),
              "Fig. 4": ("Neighbours that the ranking in three dimensions brings to the top", fig_examples), "Fig. 5": ("One letter per residue against one vector per chain", fig_firststage)}
    items = {k: N.item(k, title, f(), LEGENDS[k]) for k, (title, f) in titles.items()}
    items["Table 1"] = N.item("Table 1", "Size, time and accuracy at 7.5 million AlphaFold entries", N.table(
        t, ["Method", "B per residue", "TB at 1 billion", "Time (ms per query)", "First 100", "First 1,000", "First 100", "First 1,000"],
        groups=[("", 1), ("Size", 2), ("", 1), ("Precision", 2), ("Nearest neighbours found", 2)], bold=ours, widths=[34, 9, 9, 11, 9, 9, 9, 10]),
        "300 queries. Size: all files a search opens; TB, terabytes for a billion entries. Time: wall time for the batch of 300 queries on one A40, divided by 300; it includes loading the database for zerop v2, and not the unpacking of the strings for this work "
        "(27 s per session). Precision: share of the first hits with a TM-score of at least 0.5 normalised by the query. Nearest neighbours: share of the 100 structures most similar to the query. Paired differences with intervals: Extended Data Table 8; more "
        "configurations: Extended Data Table 5.")
    return items


HEADINGS = {
    "Most stored bytes": "Most stored bytes are coordinates or an index",
    "A coarse trace": "A coarse trace ranks almost as well as the original",
    "Ranking in three": "Ranking in 3D brings the nearest structures to the top",
    "The gain holds": "Unseen queries and 43 million structures",
    "Similar shape": "Similar shape is not common ancestry",
    "One vector per": "One vector per structure is too little",
    "Time.": "Time",
}


def method_headings(text):
    return {" ".join(m.split()): " ".join(m.split()).rstrip(".")
            for m in re.findall(r"^\*\*(.+?)\*\*", text, re.S | re.M)}


def paper():
    text = N.markdown_text("paper.ipynb")
    title = re.search(r"^# (.+)$", text, re.M).group(1)
    summary = " ".join(p for p in N.paragraphs(N.section(text, "Abstract")) if not p.startswith("*Draft"))
    methods = N.section(text, "Methods")
    body = [N.md(p) for p in N.paragraphs(N.section(text, "Introduction"))]
    body += N.text_section(N.section(text, "Results"), HEADINGS)
    body += ["<h2>Discussion</h2>"] + [N.md(p) for p in N.paragraphs(N.section(text, "Discussion"))]
    refs = N.section(text, "References")
    entries = [re.sub(r"^\d+\.\s*", "", l) for l in refs.splitlines() if re.match(r"\d+\.", l)]
    ref_html = "<ol>" + "".join("<li>" + N.inline(e) + "</li>" for e in entries) + "</ol>"
    mh = method_headings(methods)
    mbody = "".join(N.text_section(methods, mh))
    items = main_items()

    def page(delay, its):
        return (f"<h1>{title}</h1><div class='authors'>Authors and affiliations to be added</div>"
                f"<div class='summary'>{N.md(summary)}</div>"
                f"<div class='cols'>{N.article_body(body, its, delay)}</div>"
                f"<div class='cols small' style='margin-top:5mm'><h2>Methods</h2>{mbody}"
                f"<h2>Data and code availability</h2>{N.md(N.section(text, 'Data and code availability'))}</div>"
                f"<h2>References</h2><div class='refs'>{ref_html}</div>")

    bare = {k: re.sub(r"(<svg [^>]*>).*?</svg>", r"\1</svg>", h, flags=re.S) for k, h in items.items()}   # the sizes are enough to find the layout

    def build(delay):
        h = page(delay, bare); pos = {k: h.index(f"<b>{k} | ") for k in bare}; figs = [k for k in pos if k.startswith("Fig")]
        return f"<style>{N.CSS % {'running': RUNNING}}</style>{h}", [pos[k] for k in sorted(figs)]

    lay = Path("data/layout.json")   # positions of figures and tables, found by: typeset.py --fit
    if "--fit" in sys.argv:
        delay, empty = N.fit(build, sorted(items, key=lambda k: page({}, bare).index(f"<b>{k} | ")), most=4, jobs=32); print("layout", delay, "empty mm", empty); lay.write_text(json.dumps(delay))
    delay = json.loads(lay.read_text()) if lay.exists() else {}
    html = page(delay, items)
    return N.write_pdf("pdf/paper.pdf", html, RUNNING)


# ------------------------------------------------------------------ extended data
def extended():
    t = N.tables("extended_data.ipynb")
    (pub, scope, cath, size, rate, lossy, lists, ceil, held, noaa, nb, truths, fam, lddt, stages, feat, fsgpu, synth, ungapped, diff, dom, af50) = t
    L = "Extended Data Table "
    pages = []

    p = num(named(pub, "method"), 3, "published")
    pages.append(N.item(L + "1", "Published values and our reruns", N.table(
        p, ["Benchmark", "Method", "Published", "Rerun"], left=2, widths=[34, 38, 12, 16]),
        "Published: zerop preprint, sections 2.2 and 2.3. Rerun: this machine, zerop v1 (71130bf) and Foldseek (d609cff), all "
        "with exhaustive search. CATH: ROC5, our own random sample of 1,000 queries, because the published sample is not "
        "available (Supplementary Note 3). Alignment benchmarks: F1 of aligned residue pairs. Small figures: 95% interval."))

    for n, title, df, heads, legend in [
            (2, "Accuracy on SCOPe40 test folds", scope, ["Method", "Family", "Superfamily", "Fold"],
             "ROC5, 7,814 queries; 95% intervals below each value. Rows with a vector as first stage use 1,000 candidates. The "
             "interval of the row with lossy coordinates was not computed. Paired differences: Extended Data Table 9."),
            (3, "Accuracy on CATH S40", cath, ["Method", "Homologous superfamily", "Topology"],
             "ROC5, 1,000 queries; 95% intervals below each value. All settings were chosen on SCOPe or at 7.5 million entries. "
             "Paired differences: Extended Data Table 9.")]:
        pages.append(N.item(L + str(n), title, N.table(named(df, "method"), heads, bold=ours,
                     widths=[52] + [48 / (len(heads) - 1)] * (len(heads) - 1)), legend))

    ly = num(named(lossy, "alignment stage reads"), 3, *lossy.columns[1:])
    size = num(size, 2, *size.columns[1:]); size["component"] = size["component"].str.replace("C-alpha", "Cα").map(lambda s: s[0].upper() + s[1:])
    rate = num(rate, 3, *rate.columns[4:7]); rate = num(rate, 2, "bytes per residue", "error (A r.m.s.)", "largest error (A)"); rate.iloc[:, 0] = rate.iloc[:, 0].astype(str).replace("exact", "original")
    sub = lambda l, x: f"<div class='legend'><b>{l}</b>, {x}</div>"
    pages.append(N.item(L + "4", "Size of the database and of the trace", sub("a", "Bytes per residue by component, file sizes at 7.5 million entries.") + N.table(
        size, ["Component", "This work", "Vector as first stage", "Foldseek-GPU without Cα", "Foldseek-GPU", "zerop v2"], bold=lambda r: str(r.iloc[0]).startswith("Total"), widths=[30, 14, 14, 16, 13, 13])
        + sub("b", "Accuracy of the search with traces coded at different steps. Differences: paired, minus the original coordinates, 95% interval.") + N.table(
        rate, ["Step (Å)", "Error (Å)", "Largest error (Å)", "B per residue", "P@1,000", "First 100", "P@1,000, second set", "P@1,000", "First 100", "P@1,000, second set"], groups=[("", 4), ("Value", 3), ("Difference", 3)], left=0, cls="tight")
        + sub("c", "Alignment with the features of zerop, computed from lossy or exact coordinates.") + N.table(
        ly, ["Alignment stage reads", "P@100", "P@1,000", "P@100", "P@1,000", "Top 100", "Top 1,000"],
        groups=[("", 1), ("By query", 2), ("By shorter chain", 2), ("Neighbours found", 2)],
        widths=[28, 12, 12, 12, 12, 12, 12]),
        "In b, ‘first 100’ is the share of the 100 nearest neighbours in the first 100 hits; 10,000 candidates. In c, same shortlist of 3,000 candidates (32-byte codes, rerank with uncompressed vectors), all rescored in 3D; only the "
        "coordinates differ. 300 queries."))

    li = num(named(lists, "method"), 3, *lists.columns[1:])
    short = {"32 B codes alone": "32-byte codes", "32 B codes alone, supervised metric": "32-byte codes, supervised",
             "3Di scan (Foldseek-GPU prefilter)": "3Di scan", "embedding, as timed (32 B codes)": "Embedding as timed",
             "embedding, full vectors": "Full vectors", "embedding, full vectors, supervised metric": "Full vectors, supervised",
             "supervised embedding, as timed": "Supervised, as timed",
             "union of supervised embedding and 3Di scan": "Supervised ∪ 3Di scan"}
    c = ceil.copy(); c.columns = ["m", "k", "s"]
    c["m"] = c["m"].map(short)
    wide = c.pivot_table(index="k", columns="m", values="s", sort=False).sort_index()[
        [v for v in short.values() if v in set(c.m)]]
    wide = num(wide.reset_index(), 3, *wide.columns)
    wide["k"] = wide["k"].map(N.fmt(0))
    pages.append(N.item(L + "5", "Precision and neighbours found at 7.5 million entries",
        "<div class='legend'><b>a</b>, Result lists.</div>" + N.table(
            li, ["Method", "P@100", "P@1,000", "P@100", "P@1,000", "Top 100", "Top 1,000", "Top 1,000, shorter chain"],
            groups=[("", 1), ("By query", 2), ("By shorter chain", 2), ("Neighbours found", 3)], bold=ours,
            widths=[37, 8, 8, 8, 8, 9, 10, 12], cls="tight")
        + "<div class='legend'><b>b</b>, Share of the 100 nearest neighbours among the entries kept by the first stage.</div>"
        + N.table(wide, ["Entries kept"] + list(wide.columns[1:]), cls="tight")
        + sub("c", "Second set of 300 queries. No setting was chosen on them, and the search of this work was fixed before they were run.") + N.table(num(named(held, "method"), 3, *held.columns[1:]),
            ["Method", "P@100", "P@1,000", "P@100", "P@1,000"], groups=[("", 1), ("By query", 2), ("By shorter chain", 2)], bold=ours, widths=[48, 13, 13, 13, 13], cls="tight"),
        "TM-score of at least 0.5, normalised by the query unless marked. ‘–’, not run."))
    nb["query set"] = nb["query set"].map({"first (Table 1)": "Queries of Table 1", "second": "Second set"}); nb = named(nb, "method")
    pages.append(N.item(L + "5", "Continued: amino acids, and nearest neighbours of both query sets",
        sub("d", "String alignment with and without amino acids, same 10,000 candidates. Differences: without minus with.") + N.table(num(noaa, 3, *noaa.columns[2:7]),
            ["Ranking", "Alignment", "P@100", "P@1,000", "First 100", "P@100", "P@1,000", "P@1,000", "First 100", "P@1,000, second set"], groups=[("", 2), ("Queries of Table 1", 3), ("Second set", 2), ("Difference", 3)], left=2, cls="tight")
        + sub("e", "Share of the 100 nearest neighbours found, for both query sets.") + N.table(num(nb, 3, "in top 100", "in top 1,000"),
            ["Method", "First 100", "First 1,000", "First 100", "First 1,000"], groups=[("", 1), ("Share found", 2), ("This work minus method", 2)], rowgroup="query set", bold=ours, cls="tight"),
        "In e, the neighbours are the 100 entries with the highest TM-score among the first 1,000 hits of the five searches together, because no exhaustive search was made for the second set. The values of the first set therefore differ from a."))

    tr = num(named(truths, "method"), 3, *truths.columns[1:5])
    tr = num(tr, 2, truths.columns[5])
    fa = num(named(fam, "method"), 3, fam.columns[1])
    pages.append(N.item(L + "6", "Other definitions of a true neighbour",
        "<div class='legend'><b>a</b>, Precision at depth 1,000 with the TM-score (at least 0.5) normalised in four ways.</div>"
        + N.table(tr, ["Method", "Query", "Shorter chain", "Target", "Shorter chain, similar length",
                       "Hit length / query length"], bold=ours, widths=[38, 10, 11, 10, 17, 14])
        + "<div class='legend'><b>b</b>, Members of the query’s SCOPe superfamily (without its family) in the first 1,000 "
          "entries.</div>" + N.table(fa, ["Method", "Share found"], bold=ours, widths=[70, 30]),
        "‘Similar length’: hit between half and twice as long as the query. Hit length: median relative to the query. Foldseek "
        "rows in b are from the first run of the benchmark, without −e inf."))
    pages.append(N.item(L + "6", "Continued: other references for the nearest neighbours",
        sub("c", "Share of the 100 nearest neighbours found when they are defined in other ways.") + N.table(num(lddt, 3, "in top 100", "in top 1,000"),
            ["Method", "First 100", "First 1,000", "First 100", "First 1,000"], groups=[("", 1), ("Share found", 2), ("This work minus method", 2)], rowgroup="reference for the 100 nearest neighbours", bold=ours, cls="tight"),
        "Wide pool: also the first 1,000 hits of every list in this table and the candidates of the domain vectors. LDDT: value of the alignment with the query, multiplied by the aligned share of the query."))

    st = stages.copy(); st["shortlist"] = st["shortlist"].map(lambda s: s[0].upper() + s[1:]); st = num(st, 1, *st.columns[1:6])
    fe = num(feat, 0, *feat.columns)
    fg = fsgpu.pivot_table(index="million entries", columns="setting", values="ms/query", sort=False).reset_index()
    fg = num(fg, 1, *fg.columns)
    sy = num(synth, 0, "entries", "queries per batch"); sy = num(sy, 1, "ms/query")
    un = num(ungapped, 0, "entries"); un = num(un, 1, "ms/query")
    pages.append(N.item(L + "7", "Time",
        sub("a", "Time per stage for a batch of 300 queries, 7.5 million entries, one A40 (ms per query). Stages were timed separately.") + N.table(st, ["Shortlist and alignment", "First stage", "Rerank of 30,000", "Decode", "Features", "Alignment and rescoring", "Total"],
            widths=[37, 9, 11, 9, 10, 14, 10])
        + "<div class='legend'><b>b</b>, Feature computation for the candidates of a query. Queries of a batch share "
        "candidates.</div>" + N.table(fe, ["Candidates per query", "Queries per batch", "First version (ms per query)",
                                           "Version used here (ms per query)"], left=0)
        + "<div class='legend'><b>c</b>, Foldseek-GPU at different database sizes: whole command, median of three "
          "repeats (ms per query).</div>" + N.table(fg, ["Million entries"] + [name(c) for c in fg.columns[1:]], left=0)
        + "<div class='legend'><b>d</b>, Scan of synthetic 32-byte codes on one A40.</div>"
        + N.table(sy, ["Entries", "Queries per batch", "Where", "ms per query"], left=0)
        + "<div class='legend'><b>e</b>, Ungapped 3Di scan on one A40: the 7.5 million entries repeated 1 to 20 times, 300 "
          "queries, median of three repeats.</div>" + N.table(un, ["Entries", "ms per query"], left=0)))

    di = named(diff, "this work minus")
    di["queries"] = di["queries"].replace({"Table 1": "Queries of Table 1", "held-out": "Held-out queries"})
    pages.append(N.item(L + "8", "This work minus other searches", N.table(
        di, ["This work minus", "P@100", "P@1,000", "Top 100", "Top 1,000", "Superfamily in top 1,000"],
        groups=[("", 1), ("Precision", 2), ("Neighbours", 2), ("", 1)], rowgroup="queries",
        widths=[35, 13, 13, 13, 13, 13]),
        "7.5 million entries, 300 queries each; mean paired difference with the 95% interval over folds below it."))

    do = named(dom, "search", "minus")
    do["group"] = do["benchmark"] + " · " + do["search"]
    do = do[["group", "minus", "family", "superfamily", "fold or topology"]]
    pages.append(N.item(L + "9", "This work minus other searches on domain benchmarks", N.table(
        do, ["Compared with", "Family", "Superfamily", "Fold or topology"], rowgroup="group", widths=[46, 18, 18, 18]),
        "Paired difference of ROC5, with the 95% interval over folds (SCOPe40) or topologies (CATH) below it. 10,000 "
        "candidates."))

    af = named(af50, "method")
    af["queries"] = af["queries"].replace({"A": "Set A (the queries of Table 1)", "B": "Set B (held-out queries)"})
    af = num(af, 3, *af.columns[2:])
    pages.append(N.item(L + "10", "Search at 43 million AlphaFold entries", N.table(
        af, ["Method", "P@100", "P@1,000", "First 100", "First 1,000"],
        groups=[("", 1), ("Precision", 2), ("Superfamily found in", 2)], rowgroup="queries", bold=ours,
        widths=[48, 13, 13, 13, 13]),
        "43,465,746 AFDB50 entries (the first 65% of the archive) and the SCOPe40 domains. Precision: TM-score of at least "
        "0.5, normalised by the query. Superfamily: share of the other-family members of the query’s SCOPe superfamily found. "
        "All searches align 10,000 candidates."))

    html = "<h1>Extended Data</h1><div class='ed'>" + "".join(pages) + "</div>"   # tables share a page where they fit
    return N.write_pdf("pdf/extended_data.pdf", html, "Extended Data")


# ------------------------------------------------------------------ supplementary information
def supplement():
    items = N.read_items("supplement.ipynb")
    title = re.search(r"^# (.+)$", N.markdown_text("paper.ipynb"), re.M).group(1)
    out, toc, cap = [], [], None
    for kind, v in items:
        if kind == "md":
            head = re.match(r"#{1,3} (.+?)\n(.*)", v + "\n", re.S)
            if not head:
                out.append(N.md(v)); continue
            h, rest = head.group(1).strip(), head.group(2).strip()
            if h == "Supplementary Information":
                continue
            toc.append(h)
            if h.startswith("Supplementary Table"):
                cap = (h, rest)
            else:
                out.append(f"<h2>{N.inline(h)}</h2>{N.md(rest)}")
            continue
        label, ttl = cap[0].split(". ", 1)
        df = N.tidy(v)
        heads = [str(c)[0].upper() + str(c)[1:] for c in df.columns]
        out.append(N.item(label, ttl, N.table(df, heads, cls="tight" if len(df.columns) > 6 else ""), cap[1]))
    html = (f"<h1>Supplementary Information</h1><div class='authors'>{title}</div><h2>Contents</h2><ul class='toc'>"
            + "".join(f"<li>{N.inline(h)}</li>" for h in toc) + f"</ul><div class='si page'>{''.join(out)}</div>")
    return N.write_pdf("pdf/supplement.pdf", html, "Supplementary Information")


if __name__ == "__main__":
    N.figure_style()
    Path("pdf").mkdir(exist_ok=True)
    print("pages:", "paper", paper(), "· extended data", extended(), "· supplement", supplement())
