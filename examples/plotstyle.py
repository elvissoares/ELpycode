"""Common plotting style for the example notebooks.

Colours come from a validated categorical palette (fixed order) and a
one-hue ramp for ordered quantities such as temperature.  Figures are saved
in ``docs/figures/thesis/`` so that the documentation can show them.
"""
import os
import sys

import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FIGDIR = os.path.join(ROOT, "docs", "figures", "thesis")
os.makedirs(FIGDIR, exist_ok=True)

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
RAMP = {3: ["#84b9f3", "#2370cd", "#0e3d7e"],
        4: ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"],
        5: ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def use():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 160, "font.size": 10,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
        "legend.frameon": False, "legend.labelcolor": TEXT, "axes.titlesize": 10, "axes.titlecolor": TEXT,
    })


def label(ax, x, y, text, dx=4, dy=0, **kw):
    """Direct label in text colour, offset in points from (x, y)."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                color=TEXT, fontsize=8.5, va="center", **kw)


def panel(ax, letter):
    ax.text(0.5, -0.24, f"({letter})", transform=ax.transAxes, ha="center", color=TEXT, fontweight="bold")


def save(fig, name):
    fig.tight_layout()
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    return path
