"""Figure 1: discharge capacity of the four CALCE CS2 cells, in the style of the other result figures.
Needs matplotlib + pandas:
    python paper/figures/make_capacity_figure.py

The retained cycles of data/cleaned/CS2_3x.pkl, numbered consecutively 1..N as in
Figure 4 and in the text (e.g. cycles 53-142 of CS2_38), so each cell ends at its Table 1 count
(854 / 943 / 1007 / 993).
Cell colours as in Figure 3 (make_result_figures.py, CELL_COL). Writes capacity_degradation.pdf/.png.
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]   # project folder
FIG = Path(__file__).resolve().parent
C_NOM = 1.1

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
CELL_COL = {"35": "#7f7f7f", "36": "#4c72b0", "37": "#55a868", "38": "#c44e52"}


def main():
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    for cell, col in CELL_COL.items():
        d = pd.read_pickle(ROOT / f"data/cleaned/CS2_{cell}.pkl")
        ax.plot(range(1, len(d) + 1), d["capacity_Ah"], color=col, lw=1.0, label=f"CS2$\\_${cell}")
    ax.axhline(C_NOM, color="#999999", lw=0.5, ls=(0, (3, 3)))
    ax.text(1010, C_NOM + 0.015, "rated 1.1 Ah", ha="right", va="bottom", fontsize=6.5, color="#777777")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Discharge capacity (Ah)")
    ax.set_xlim(0, 1020)
    ax.set_ylim(0.1, 1.2)
    ax.grid(lw=0.4, alpha=0.4)
    ax.legend(loc="lower left", frameon=False)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(FIG / f"capacity_degradation.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)
    print("saved capacity_degradation")


if __name__ == "__main__":
    main()
