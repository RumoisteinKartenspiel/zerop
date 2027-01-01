"""Typeset an executed paper notebook in the layout of a Nature article (PDF via WeasyPrint).

The notebooks stay the record of text and numbers. This module reads their rendered outputs; `typeset.py` of each paper
chooses which rows and columns are printed and draws the figures. The same file is used by zerop and FoldFusion.
"""
import html
import io
import re

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import mistune
import nbformat
import pandas as pd

MM = 1 / 25.4
ONE_COL, TWO_COL = 89 * MM, 183 * MM
BLUE, VERMILLION, GREEN, ORANGE, PURPLE, SKY, GREY, BLACK = (
    "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#8C8C8C", "#000000")

_md = mistune.create_markdown(escape=False, plugins=["table"])


# ---------------------------------------------------------------- notebook reading
def read_items(path):
    """Rendered outputs of a notebook, in order: ('md', text) and ('table', DataFrame)."""
    out = []
    for c in nbformat.read(path, 4).cells:
        if c.cell_type == "markdown":
            out.append(("md", c.source))
            continue
        for o in c.outputs:
            d = o.get("data", {})
            if "text/markdown" in d:
                out.append(("md", "".join(d["text/markdown"])))
            elif "text/html" in d and "<table" in "".join(d["text/html"]):
                out.append(("table", pd.read_html(io.StringIO("".join(d["text/html"])), index_col=0)[0]))
    return out


def tables(path):
    return [v for k, v in read_items(path) if k == "table"]


def markdown_text(path):
    return "\n\n".join(v for k, v in read_items(path) if k == "md")


def section(text, name):
    """Body of the '## name' section."""
    m = re.search(r"^## " + re.escape(name) + r"\s*\n(.*?)(?=^## |^### |\Z)", text, re.S | re.M)
    if not m:
        raise KeyError(name)
    return m.group(1).strip()


def paragraphs(body):
    return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


def md(text):
    return _md(text)


def inline(text):
    h = _md(str(text)).strip()
    return h[3:-4] if h.startswith("<p>") and h.endswith("</p>") else h


# ---------------------------------------------------------------- figures
def figure_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "legend.frameon": False, "legend.handlelength": 1.6, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "svg.fonttype": "path", "savefig.dpi": 300, "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    })


def panel(ax, letter, dx=-30, dy=4):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                fontsize=8, fontweight="bold", va="bottom", ha="left")


def svg(fig):
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    s = buf.getvalue()
    return s[s.index("<svg"):]


# ---------------------------------------------------------------- tables
_CI = re.compile(r"^\s*([+\-−]?[\d.,]+)\s*\[\s*([+\-−]?[\d.,]+)\s*,\s*([+\-−]?[\d.,]+)\s*\]\s*$")


def minus(s):
    return re.sub(r"(?<![\w.])-(?=\d)", "−", s)


def cell(v):
    """One table cell: 'x [lo, hi]' is set as x with the interval below it; missing values as an en dash."""
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v) in ("", "nan"):
        return "–"
    s = str(v)
    m = _CI.match(s)
    if m:
        a, lo, hi = (minus(x) for x in m.groups())
        return f'{a}<span class="ci">{lo} to {hi}</span>'
    if re.match(r"[+\-] ", s):  # a leading "+ " is a label, not a list
        s = "\\" + s
    return inline(minus(s))


def fmt(digits):
    def f(v):
        if v is None or (isinstance(v, float) and pd.isna(v)) or str(v) == "":
            return v
        try:
            return f"{float(v):,.{digits}f}"
        except ValueError:
            return v
    return f


def tidy(df):
    """Same number of decimals down each column; thousands separators for integers."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == float:
            v = df[c].dropna()
            d = max((len(f"{x:.3f}".rstrip("0").split(".")[1]) for x in v), default=0)
            df[c] = df[c].astype(object).map(lambda x, d=d: x if pd.isna(x) else f"{x:,.{d}f}")
        elif df[c].dtype.kind == "i":
            df[c] = df[c].map("{:,}".format)
    return df


def table(df, heads=None, groups=None, left=1, bold=None, rowgroup=None, widths=None, cls=""):
    """HTML table. heads: column titles. groups: [(title, n_columns)] above them. left: left-aligned columns.
    bold(row) marks rows of this work. rowgroup: column whose value becomes a sub-heading row (and is not a column)."""
    cols = [c for c in df.columns if c != rowgroup]
    heads = heads or cols
    assert len(heads) == len(cols), (heads, cols)
    out = [f'<table class="{cls}">']
    if widths:
        out.append("<colgroup>" + "".join(f'<col style="width:{w}%">' for w in widths) + "</colgroup>")
    out.append("<thead>")
    if groups:
        out.append("<tr class='groups'>" + "".join(
            f'<th colspan="{n}">' + (f"<span>{inline(t)}</span>" if t else "") + "</th>" for t, n in groups) + "</tr>")
    out.append("<tr>" + "".join(f'<th class="{"l" if i < left else ""}">{inline(h)}</th>' for i, h in enumerate(heads))
               + "</tr></thead><tbody>")
    last = object()
    for _, r in df.iterrows():
        if rowgroup and r[rowgroup] != last:
            last = r[rowgroup]
            out.append(f'<tr class="rowgroup"><td class="l" colspan="{len(cols)}">{inline(str(last))}</td></tr>')
        b = ' class="ours"' if bold is not None and bold(r) else ""
        out.append(f"<tr{b}>" + "".join(
            f'<td class="{"l" if i < left else ""}">{cell(r[c])}</td>' for i, c in enumerate(cols)) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


# ---------------------------------------------------------------- display items and documents
def item(label, title, body, legend="", cls=""):
    """A figure or table with its legend. Figures carry title and legend below, tables the title above."""
    cap = f'<b>{label} | {inline(title)}{"." if "Fig." in label else ""}</b>'
    leg = inline(legend) if legend else ""
    if "Fig." in label:  # bold lower-case panel letters in figure legends: "a, ...", "b, ..."
        leg = re.sub(r"(^|(?<=\. ))([a-f])(?=, )", r"<b>\2</b>", leg)
    if "Fig." in label:
        return f'<div class="item {cls}">{body}<div class="legend">{cap} {leg}</div></div>'
    foot = f'<div class="legend">{leg}</div>' if leg else ""
    return f'<div class="item {cls}"><div class="tabtitle">{cap}</div>{body}{foot}</div>'


def article_body(pieces, items):
    """pieces: list of html strings; items: {label: html}. Each item follows the first piece that cites its label."""
    placed, out = set(), []
    for p in pieces:
        out.append(p)
        plain = re.sub(r"<[^>]+>", "", p)
        for label, h in items.items():
            if label not in placed and re.search(r"(?<!Data )(?<!Supplementary )" + re.escape(label) + r"(?!\d)", plain):
                placed.add(label)
                out.append(h)
    out += [h for label, h in items.items() if label not in placed]
    return "".join(out)


def text_section(text, headings):
    """Paragraphs as HTML. A paragraph that starts with a bold lead sentence gets the short subheading given for it."""
    out = []
    for p in paragraphs(text):
        m = re.match(r"\*\*(.+?)\*\*\s*", p, re.S)
        if m:
            lead = " ".join(m.group(1).split())
            key = next((k for k in headings if lead.startswith(k)), None)
            if key is None:
                raise KeyError("no subheading for: " + lead)
            out.append(f"<h3>{html.escape(headings[key])}</h3>")
            p = p[m.end():]
        out.append(md(p))
    return out


CSS = """
@page { size: 210mm 276mm; margin: 16mm 13.5mm 16mm 13.5mm;
  @top-left { content: "%(running)s"; font: bold 8pt 'Liberation Sans'; color: #b3341f; }
  @top-right { content: "Draft"; font: 7.5pt 'Liberation Sans'; color: #777; }
  @bottom-right { content: counter(page); font: 7.5pt 'Liberation Sans'; color: #444; } }
html { font: 9pt/1.36 'Liberation Serif'; color: #111; hyphens: auto; }
body { margin: 0; }
h1 { font: bold 20pt/1.15 'Liberation Sans'; margin: 2mm 0 3mm; max-width: 165mm; hyphens: none; }
h2 { font: bold 10.5pt 'Liberation Sans'; margin: 4mm 0 1.5mm; break-after: avoid; hyphens: none; }
h3 { font: bold 9pt 'Liberation Sans'; margin: 3mm 0 0.8mm; break-after: avoid; hyphens: none; }
p { margin: 0 0 1.6mm; text-align: justify; orphans: 3; widows: 3; }
sup { font-size: 65%%; line-height: 0; }
a { color: #0b5394; text-decoration: none; overflow-wrap: anywhere; }
code { font: 90%% 'Liberation Mono', monospace; overflow-wrap: anywhere; }
.authors { font: 9pt 'Liberation Sans'; color: #777; margin-bottom: 4mm; }
.summary { border-top: 0.8pt solid #111; border-bottom: 0.4pt solid #999; padding: 3mm 0 1.5mm; margin-bottom: 4mm;
  font-size: 10pt; line-height: 1.38; font-weight: bold; }
.cols { columns: 2; column-gap: 5mm; }
.cols > h2:first-child { margin-top: 0; }
.small { font-size: 8pt; line-height: 1.3; }
.refs { font-size: 7.4pt; line-height: 1.28; columns: 2; column-gap: 5mm; }
.refs ol { margin: 0; padding-left: 5mm; }
.refs li { margin-bottom: 0.8mm; break-inside: avoid; hyphens: none; }
.item { column-span: all; break-inside: avoid; margin: 3mm 0 4mm; }
.item svg { display: block; margin: 0 auto 2mm; max-width: 100%%; height: auto; }
.legend { font: 7.3pt/1.32 'Liberation Sans'; text-align: justify; margin-top: 1.5mm; }
.legend p { margin: 0; }
.tabtitle { font: 8pt 'Liberation Sans'; border-top: 1.6pt solid #b3341f; padding: 1.4mm 0; }
table { width: 100%%; border-collapse: collapse; font: 7pt/1.22 'Liberation Sans'; hyphens: none;
  border-bottom: 0.6pt solid #111; }
thead { display: table-header-group; }
th { font-weight: bold; text-align: center; vertical-align: bottom; padding: 1mm 0.9mm; border-bottom: 0.6pt solid #111; }
tr.groups th { border-bottom: 0; padding-bottom: 0.4mm; }
tr.groups th span { display: block; border-bottom: 0.4pt solid #555; padding-bottom: 0.4mm; }
td { text-align: center; vertical-align: top; padding: 0.75mm 0.9mm; }
tbody tr:nth-child(even) { background: #f3f3f3; }
tr { break-inside: avoid; }
th.l, td.l { text-align: left; }
tr.ours td { font-weight: bold; }
tr.rowgroup td { font-style: italic; border-top: 0.4pt solid #888; background: #fff; padding-top: 1.2mm; break-after: avoid; }
.ci { display: block; font-size: 5.6pt; color: #555; font-weight: normal; white-space: nowrap; }
table.tight { font-size: 6.3pt; }
table.tight th, table.tight td { padding-left: 0.5mm; padding-right: 0.5mm; }
table.compact { line-height: 1.1; }
table.compact td { padding-top: 0.3mm; padding-bottom: 0.3mm; }
table.compact tr.rowgroup td { padding-top: 0.6mm; }
.page { break-before: page; }
.page .item { break-inside: auto; margin-top: 0; }
.page .item + .item { margin-top: 7mm; }
.si h2 { font-size: 11pt; margin-top: 6mm; }
.si { font-size: 9.5pt; }
.si .item { break-inside: auto; margin: 4mm 0 6mm; }
.si .tabtitle { break-after: avoid; }
.toc { font: 9pt/1.6 'Liberation Sans'; padding-left: 0; list-style: none; }
"""


def write_pdf(path, body, running):
    import weasyprint
    page = f"<!doctype html><html lang='en-GB'><meta charset='utf-8'><style>{CSS % {'running': running}}</style><body>{body}</body></html>"
    doc = weasyprint.HTML(string=page, base_url=".").render()
    doc.write_pdf(path)
    return len(doc.pages)
