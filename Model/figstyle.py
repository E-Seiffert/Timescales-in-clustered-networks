"""Shared plot style. Figures are written to figures/ as PDF (editable text)
and PNG."""
from pathlib import Path

import matplotlib as mpl

FIGDIR = Path(__file__).resolve().parent / "figures"
REF_GREY = "#9A9A9A"             # uncoupled unit and other references


def set_style():
    mpl.rcParams.update({
        "pdf.fonttype": 42,                 # text stays editable in the PDF
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_figure(fig, name):
    FIGDIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}")
