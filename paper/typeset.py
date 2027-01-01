"""PDFs of the search paper in Nature layout: pdf/paper.pdf, pdf/extended_data.pdf, pdf/supplement.pdf.
Text and numbers come from the executed notebooks and data/; this file only chooses columns, names and figures."""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import natfmt as N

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
def fig1():
    d = pd.read_csv("data/nm_ceiling.csv"); d.columns = ["m", "k", "s"]
    fig, ax = plt.subplots(figsize=(120 * N.MM, 68 * N.MM))
    for key, lab, colour, ls, mk in [
            ("3Di scan (Foldseek-GPU prefilter)", "3Di scan", N.VERMILLION, "-", "o"),
            ("embedding, full vectors, supervised metric", "Embedding, supervised", N.BLUE, "-", "s"),
            ("embedding, full vectors", "Embedding", N.SKY, "-", "^"),
            ("embedding, as timed (32 B codes)", "Embedding, 32-byte code", N.SKY, ":", "v")]:
        g = d[d.m == key].sort_values("k")
        ax.plot(g.k, 100 * g.s, color=colour, ls=ls, marker=mk, label=lab)
    ax.set_xscale("log"); ax.set_ylim(0, 100)
    ax.set_xlabel("Entries kept by the first stage (of 7.5 million)")
    ax.set_ylabel("100 nearest neighbours kept (%)")
    ax.legend(loc="lower right")
    fig.tight_layout(pad=0.4)
    return N.svg(fig)


def fig2():
    d = pd.read_csv("data/nm_main.csv")
    d.columns = ["m", "b", "tb", "index", "ms", "p100", "p1000", "r"]
    show = [("this work", "This work", N.VERMILLION, "o", True),
            ("embedding first stage, 10,000 candidates", "Embedding as first stage", N.GREY, "D", True),
            ("supervised embedding, 10,000 candidates", "Supervised embedding", N.GREY, "D", False),
            ("Foldseek-GPU without C-alpha, default", "Foldseek-GPU without Cα, default", N.GREEN, "^", False),
            ("Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf", "Foldseek-GPU without Cα, 10,000", N.GREEN, "^", True),
            ("Foldseek-GPU, default", "Foldseek-GPU, default", N.ORANGE, "s", False),
            ("Foldseek-GPU, --max-seqs 10000 -e inf", "Foldseek-GPU, 10,000", N.ORANGE, "s", True),
            ("zerop v2, GPU + 3D, 1,000 candidates", "zerop v2, 1,000", N.PURPLE, "v", False),
            ("zerop v2, GPU + 3D, 10,000 candidates", "zerop v2, 10,000", N.PURPLE, "v", True)]
    fig, axs = plt.subplots(1, 3, figsize=(N.TWO_COL, 74 * N.MM))
    panels = [("p1000", "Precision at depth 1,000"), ("r", "Share of 100 nearest neighbours found"),
              ("ms", "Time per query (ms)")]
    for ax, (col, title), letter in zip(axs, panels, "abc"):
        for key, lab, colour, mk, filled in show:
            p = d[d.m == key].iloc[0]
            ax.plot(p.b, p[col], ls="", marker=mk, ms=5, color=colour, mfc=colour if filled else "white", label=lab)
        ax.set_xscale("log"); ax.set_xlim(1.2, 25)
        ax.set_xticks([1.5, 3, 9, 18], ["1.5", "3", "9", "18"]); ax.minorticks_off()
        ax.set_xlabel("Disk (bytes per residue)"); ax.set_ylabel(title)
        if col == "ms":
            ax.set_yscale("log"); ax.set_ylim(50, 2000)
            ax.set_yticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1,000", "2,000"])
        else:
            ax.set_ylim(0, 1)
        N.panel(ax, letter)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.17, 1, 0.97), w_pad=2.4)
    return N.svg(fig)


# ------------------------------------------------------------------ main text
def main_items():
    t1, t2, t3, t4 = N.tables("paper.ipynb")
    t1 = num(named(t1, "method"), 2, "disk B/residue", "disk TB at 1 billion")
    t1 = num(t1, 3, "P@100", "P@1000", "recall of 100 nearest neighbours")
    t1 = num(t1, 0, "first-stage index, B/entry", "ms/query at 7.5 M")
    t2 = num(t2, 2, *t2.columns[1:])
    t2["component"] = t2["component"].str.replace("C-alpha", "Cα").map(lambda s: s[0].upper() + s[1:])
    t3 = num(named(t3, "method"), 3, *t3.columns[1:])
    t4 = t4.copy()
    t4["shortlist"] = t4["shortlist"].map(lambda s: s[0].upper() + s[1:])
    t4 = num(t4, 1, "first stage", "rerank of 30,000 (host RAM)", "decode", "feature computation",
             "alignment and 3D rescoring")
    legends = {
        "Table 1": "Each row is one configuration for which size, time and accuracy were all measured. B per residue: bytes on disk "
                   "per residue; TB: terabytes for 1 billion entries (linear in the number of entries). Index: bytes per entry that "
                   "the first stage scans; zerop v2 streams its index, the others keep it on the GPU. Time: batch of 300 queries on "
                   "one A40. P@100, P@1,000: precision, TM-score of at least 0.5 normalised by the query. Recall: share of the 100 "
                   "nearest neighbours in the first 1,000 hits. Rows of this work are bold. Paired differences with intervals: "
                   "Extended Data Table 8.",
        "Table 2": "File sizes at 7.5 million entries. The embedding column has the same data and a vector per structure as first "
                   "stage. zerop v2 stores no 3Di string. The 3Di string of Foldseek-GPU is its first-stage index. Foldseek-GPU "
                   "without Cα cannot return or superpose structures.",
        "Table 3": "300 further queries from test folds. No setting was chosen on them, and the search of this work was fixed "
                   "before they were run. Columns as in Table 1.",
        "Table 4": "Batch of 300 queries, 7.5 million entries, one A40. Stages were timed separately, so their sum differs "
                   "slightly from the total. In the scan rows, ‘first stage’ is the gapless 3Di scan; ‘decode’ includes reading "
                   "the traces.",
        "Fig. 1": "Share of the 100 nearest TM-align neighbours among the entries that the first stage passes on, mean over 300 "
                  "queries at 7.5 million entries. This share is an upper limit for the whole search. The 32-byte code curve "
                  "includes the rerank with 256-byte vectors. Beyond 50,000 entries the embeddings act as a filter for a later "
                  "scan. All values: Extended Data Table 5.",
        "Fig. 2": "a, Precision at depth 1,000. b, Share of the 100 nearest neighbours in the first 1,000 hits. c, Time per query "
                  "at 7.5 million entries. Each point is one configuration of Table 1 (some variants are left out). Filled: "
                  "10,000 candidates (embedding and this work as timed); open: other settings.",
    }
    items = {
        "Table 1": N.item("Table 1", "Size, time and accuracy at 7.5 million AlphaFold entries", N.table(
            t1, ["Method", "B per residue", "TB at 1 billion", "Index (B per entry)", "Time (ms per query)", "P@100",
                 "P@1,000", "Recall of 100 nearest"],
            groups=[("", 1), ("Size", 3), ("", 1), ("Accuracy", 3)], bold=ours,
            widths=[34, 8, 8, 11, 11, 8, 8, 12]), legends["Table 1"]),
        "Fig. 1": N.item("Fig. 1", "How much of the true neighbourhood survives the first stage", fig1(), legends["Fig. 1"]),
        "Table 2": N.item("Table 2", "Bytes per residue by component", N.table(
            t2, ["Component", "This work", "Embedding first stage", "Foldseek-GPU without Cα", "Foldseek-GPU", "zerop v2"],
            bold=lambda r: str(r.iloc[0]).startswith("Total"), widths=[30, 14, 14, 16, 13, 13]), legends["Table 2"]),
        "Fig. 2": N.item("Fig. 2", "Size, accuracy and time", fig2(), legends["Fig. 2"]),
        "Table 3": N.item("Table 3", "Held-out queries at 7.5 million entries", N.table(
            t3, ["Method", "P@100", "P@1,000", "P@100", "P@1,000"],
            groups=[("", 1), ("Normalised by query", 2), ("Normalised by shorter chain", 2)], bold=ours,
            widths=[48, 13, 13, 13, 13]), legends["Table 3"]),
        "Table 4": N.item("Table 4", "Where the time goes", N.table(
            t4, ["Shortlist and alignment", "First stage", "Rerank of 30,000", "Decode", "Features", "Alignment and rescoring",
                 "Total"], groups=[("", 1), ("Time per stage (ms per query)", 6)],
            widths=[37, 9, 11, 9, 10, 14, 10]), legends["Table 4"]),
    }
    return items


HEADINGS = {
    "Coordinates are two thirds": "Coordinates change little in the search",
    "A coarse trace": "A coarse trace is cheap",
    "One vector per structure": "One vector loses most neighbours",
    "One letter per residue": "One letter per residue recovers them",
    "Coarse coordinates are enough": "Coarse coordinates rank the hits",
    "Two rankings": "Two rankings for two questions",
    "The two first stages": "The first stages find different things",
    "Time.": "Time",
    "At 43 million": "Search of 43 million entries",
    "A smaller scan": "A smaller scan",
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
    html = (f"<h1>{title}</h1><div class='authors'>Authors and affiliations to be added</div>"
            f"<div class='summary'>{N.md(summary)}</div>"
            f"<div class='cols'>{N.article_body(body, main_items())}</div>"
            f"<div class='cols small' style='margin-top:5mm'><h2>Methods</h2>{mbody}"
            f"<h2>Data and code availability</h2>{N.md(N.section(text, 'Data and code availability'))}</div>"
            f"<h2>References</h2><div class='refs'>{ref_html}</div>")
    return N.write_pdf("pdf/paper.pdf", html, RUNNING)


# ------------------------------------------------------------------ extended data
def extended():
    t = N.tables("extended_data.ipynb")
    (pub, scope, cath, lossy, lists, ceil, truths, fam, feat, fsgpu, synth, ungapped, diff, dom, af50) = t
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
    pages.append(N.item(L + "4", "Lossy against exact coordinates at 7.5 million entries", N.table(
        ly, ["Alignment stage reads", "P@100", "P@1,000", "P@100", "P@1,000", "Top 100", "Top 1,000"],
        groups=[("", 1), ("By query", 2), ("By shorter chain", 2), ("Neighbours found", 2)],
        widths=[28, 12, 12, 12, 12, 12, 12]),
        "Same shortlist of 3,000 candidates (32-byte codes, rerank with uncompressed vectors), all rescored in 3D; only the "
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
        + N.table(wide, ["Entries kept"] + list(wide.columns[1:]), cls="tight"),
        "TM-score of at least 0.5, normalised by the query unless marked. ‘–’, not run."))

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

    fe = num(feat, 0, *feat.columns)
    fg = fsgpu.pivot_table(index="million entries", columns="setting", values="ms/query", sort=False).reset_index()
    fg = num(fg, 1, *fg.columns)
    sy = num(synth, 0, "entries", "queries per batch"); sy = num(sy, 1, "ms/query")
    un = num(ungapped, 0, "entries"); un = num(un, 1, "ms/query")
    pages.append(N.item(L + "7", "Time",
        "<div class='legend'><b>a</b>, Feature computation for the candidates of a query. Queries of a batch share "
        "candidates.</div>" + N.table(fe, ["Candidates per query", "Queries per batch", "First version (ms per query)",
                                           "Version used here (ms per query)"], left=0)
        + "<div class='legend'><b>b</b>, Foldseek-GPU at different database sizes: whole command, median of three "
          "repeats (ms per query).</div>" + N.table(fg, ["Million entries"] + [name(c) for c in fg.columns[1:]], left=0)
        + "<div class='legend'><b>c</b>, Scan of synthetic 32-byte codes on one A40.</div>"
        + N.table(sy, ["Entries", "Queries per batch", "Where", "ms per query"], left=0)
        + "<div class='legend'><b>d</b>, Ungapped 3Di scan on one A40: the 7.5 million entries repeated 1 to 20 times, 300 "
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

    html = "<h1>Extended Data</h1>" + pages[0] + "".join(f"<div class='page'>{p}</div>" for p in pages[1:])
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
