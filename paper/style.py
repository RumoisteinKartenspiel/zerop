"""Shared figure style for the companion papers (zerop search paper and FoldFusion alignment paper).

Written by the zerop lead 2026-12-15; the same file is copied to /home/noahh/frontier_testbed/papers/style.py.
Import it in every notebook:  import style; style.apply()
Rules (PAPER_NOTEBOOK.md): one fixed colour per method everywhere, colour-blind-safe palette (Okabe-Ito),
95 % paired cluster bootstrap intervals as error bars, axes with units, no chart junk, vector PDF + PNG.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito palette (colour-blind safe)
OKABE = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}

# One colour per method family, identical in both papers. Keys are canonical method names used in the CSVs.
METHOD_COLORS = {
    "ours": OKABE["vermillion"],        # this work (zerop frontier engine / FoldFusion): always vermillion
    "ours_fast": "#F4A582",              # lighter vermillion for a fast mode of ours
    "0p": OKABE["blue"],                 # upstream zerop (Boger & Doudna 2026)
    "foldseek": OKABE["green"],          # Foldseek
    "foldseek_exh": "#7FCDB4",           # Foldseek exhaustive (lighter green)
    "foldmason": OKABE["purple"],        # FoldMason
    "foldmason_r100": "#E3B5D2",
    "other1": "#595959", "other2": "#8C8C8C", "other3": "#BFBFBF",   # other tools: grey shades
}
METHOD_MARKERS = {"ours": "o", "ours_fast": "o", "0p": "s", "foldseek": "^", "foldseek_exh": "^",
                  "foldmason": "D", "foldmason_r100": "D", "other1": "v", "other2": "v", "other3": "v"}
METHOD_LABELS = {"ours": "This work", "ours_fast": "This work (fast)", "0p": "0p (upstream)", "foldseek": "Foldseek",
                 "foldseek_exh": "Foldseek (exhaustive)", "foldmason": "FoldMason", "foldmason_r100": "FoldMason R100"}

# Status labels for captions
PRELIM = "PRELIMINARY (development data / method not frozen)"
FINAL = "FINAL (test data, frozen method, final protocol)"


def color(method):
    return METHOD_COLORS.get(method, METHOD_COLORS["other2"])


def marker(method):
    return METHOD_MARKERS.get(method, "o")


def label(method):
    return METHOD_LABELS.get(method, method)


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "lines.linewidth": 1.2,
        "lines.markersize": 4, "errorbar.capsize": 2, "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    })


def errbar(ax, x, y, lo=None, hi=None, method="ours", **kw):
    """Point with 95 % interval (lo/hi absolute values)."""
    yerr = None if lo is None else [[y - lo], [hi - y]] if not hasattr(y, "__len__") else [y - lo, hi - y]
    return ax.errorbar(x, y, yerr=yerr, fmt=marker(method), color=color(method), label=label(method), **kw)


def save(fig, name, outdir="figures"):
    """Write figures/<name>.pdf and .png."""
    d = Path(outdir); d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(d / f"{name}.png", bbox_inches="tight", dpi=200)
    return d / f"{name}.pdf"


# Widths in inches for journal layouts
ONE_COL = 3.5
TWO_COL = 7.2
