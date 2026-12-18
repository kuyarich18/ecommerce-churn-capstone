"""Shared chart style: one palette and thin, recessive axes for every figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RETAINED, CHURNED = "#257de0", "#f47230"   # categorical slots 1 and 2
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = "Blues"
DIV_CMAP = "RdBu_r"   # diverging, neutral midpoint


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelcolor": TEXT2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "lines.linewidth": 2,
    })


def save(fig, name: str, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


set_style()
