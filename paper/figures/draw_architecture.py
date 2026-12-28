"""Figure 2: the per-channel Mamba model, graph mixer drawn dashed (ablated).

Regenerate with:
    python paper/figures/draw_architecture.py \
        paper/figures/architecture.pdf paper/figures/architecture.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

out_pdf = sys.argv[1]
out_png = sys.argv[2]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.size": 8,
})

FS = 7.6          # label font size
FS_S = 6.6        # small font size
GREY = "#444444"
FILL = "#f2f2f2"
EDGE = "#222222"
COL = {"V": "#1f77b4", "I": "#d62728", "R": "#2ca02c"}
LANES = {"V": 42.0, "I": 28.0, "R": 14.0}
BH = 7.0          # box height

fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.set_xlim(0, 126)
ax.set_ylim(0, 55)
ax.set_aspect("equal")
ax.axis("off")


def box(x0, x1, yc, text, fs=FS, fill=FILL, ls="-", lw=0.8, h=BH, rounding=1.2, color=EDGE):
    p = FancyBboxPatch((x0, yc - h / 2), x1 - x0, h,
                       boxstyle=f"round,pad=0,rounding_size={rounding}",
                       fc=fill, ec=color, lw=lw, ls=ls, zorder=3)
    ax.add_patch(p)
    ax.text((x0 + x1) / 2, yc, text, ha="center", va="center", fontsize=fs, zorder=4)


def arrow(x0, x1, y, color=GREY, lw=0.8, z=2):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=6), zorder=z)


def plus(x, y, r=1.35):
    ax.add_patch(Circle((x, y), r, fc="white", ec=EDGE, lw=0.8, zorder=4))
    ax.text(x, y, "+", ha="center", va="center", fontsize=FS + 1, zorder=5)


def bypass(x0, x1, y, dy=5.2):
    """Residual skip: up from the lane at x0, across, down into the + at x1."""
    ax.plot([x0, x0, x1, x1], [y, y + dy, y + dy, y + 1.35],
            color=GREY, lw=0.7, zorder=2)
    ax.annotate("", xy=(x1, y + 1.35), xytext=(x1, y + 2.4),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7,
                                shrinkA=0, shrinkB=0, mutation_scale=5), zorder=2)


# ---------------------------------------------------------------- input panel
ax.add_patch(FancyBboxPatch((1.5, 5.5), 13.5, 46.5,
                            boxstyle="round,pad=0,rounding_size=1.5",
                            fc="white", ec=GREY, lw=0.7, zorder=1))
ax.text(8.25, 49.5, "Input cycle", ha="center", va="center", fontsize=FS)
ax.text(8.25, 46.6, r"$128 \times 3$", ha="center", va="center", fontsize=FS_S)
t = np.linspace(0, 1, 60)
sig = {
    "V": np.minimum(0.15 + 1.1 * t ** 0.6, 0.95),   # CC-CV charge: rising, then held at 4.2 V
    "I": np.where(t < 0.72, 0.7, 0.7 * np.exp(-(t - 0.72) * 9)),  # constant current, then CV tail
    "R": np.full_like(t, 0.45),                  # per-cycle scalar, broadcast
}
for c, yc in LANES.items():
    xs = 3.2 + t * 8.2
    ys = yc - 2.6 + sig[c] * 4.8
    ax.plot(xs, ys, color=COL[c], lw=1.1, zorder=3)
    ax.plot([3.2, 11.4], [yc - 2.6, yc - 2.6], color="#bbbbbb", lw=0.5, zorder=2)
    ax.text(12.6, yc + 2.3, c, ha="center", va="center", fontsize=FS, color=COL[c])

# ---------------------------------------------------------------- embeddings
for c, yc in LANES.items():
    arrow(15.0, 18.5, yc)
    box(18.5, 27.0, yc, "Embed\n" + r"$1 \to d$", fs=FS_S)
    arrow(27.0, 31.0, yc)

# ---------------------------------------------------------------- block
BX0, BX1 = 31.0, 80.0
ax.add_patch(FancyBboxPatch((BX0, 1.5), BX1 - BX0, 51.5,
                            boxstyle="round,pad=0,rounding_size=2",
                            fc="#fafafa", ec=EDGE, lw=0.9, zorder=1))
ax.text((BX0 + BX1) / 2, 50.8, r"$\times\, L$ blocks", ha="center", va="center",
        fontsize=FS, zorder=4)

# per-channel temporal mixing (one Mamba-2 per lane)
for c, yc in LANES.items():
    box(34.0, 38.5, yc, "LN", fs=FS_S)
    arrow(38.5, 40.5, yc)
    box(40.5, 51.0, yc, "Mamba-2", fs=FS, color=COL[c], lw=1.0)
    arrow(51.0, 53.2, yc)
    plus(54.5, yc)
    bypass(32.5, 54.5, yc)
    arrow(32.0, 34.0, yc)
    arrow(55.85, 58.0, yc)

# cross-channel graph mixer (dashed, ablated)
MX0, MX1 = 58.0, 72.5
ax.add_patch(FancyBboxPatch((MX0, 3.5), MX1 - MX0, 42.5,
                            boxstyle="round,pad=0,rounding_size=1.5",
                            fc="white", ec=EDGE, lw=0.9, ls=(0, (3, 2)), zorder=2))
ax.text((MX0 + MX1) / 2, 10.6, "Cross-channel", ha="center", va="center", fontsize=FS_S)
ax.text((MX0 + MX1) / 2, 8.3, "graph mixer", ha="center", va="center", fontsize=FS_S)
ax.text((MX0 + MX1) / 2, 5.9, "(ablated)", ha="center", va="center", fontsize=FS_S,
        style="italic", color=GREY)
# 3x3 adjacency icon in the middle lane
gx0, gy0, cell = 61.05, LANES["I"] - 4.2, 2.8
shade = np.array([[0.62, 0.30, 0.30], [0.30, 0.62, 0.30], [0.30, 0.30, 0.62]])
for i in range(3):
    for j in range(3):
        ax.add_patch(Rectangle((gx0 + j * cell, gy0 + (2 - i) * cell), cell, cell,
                               fc=str(1 - 0.75 * shade[i, j]), ec=EDGE, lw=0.5, zorder=3))
ax.text(gx0 + 1.5 * cell, gy0 + 3 * cell + 1.8, r"$\mathbf{A}\;(3 \times 3)$",
        ha="center", va="center", fontsize=FS_S, zorder=4)
# lanes through the mixer: V and R lanes bend toward the grid, I lane passes through
for c, yc in LANES.items():
    xl, xr = gx0 - 1.5, gx0 + 3 * cell + 1.5
    ym = LANES["I"] + (yc - LANES["I"]) * 0.28
    ax.plot([MX0, xl], [yc, yc], color=COL[c], lw=0.8, zorder=2)
    ax.plot([xr, MX1], [yc, yc], color=COL[c], lw=0.8, zorder=2)
    ax.plot([xl, xl, gx0], [yc, ym, ym], color=COL[c], lw=0.8, zorder=2)
    ax.plot([gx0 + 3 * cell, xr, xr], [ym, ym, yc], color=COL[c], lw=0.8, zorder=2)
    plus(75.3, yc)
    ax.plot([MX1, 73.95], [yc, yc], color=GREY, lw=0.7, zorder=2)
    bypass(56.9, 75.3, yc)
    arrow(76.65, 80.0, yc)

# ---------------------------------------------------------------- readout
for c, yc in LANES.items():
    arrow(80.0, 82.5, yc)
    box(82.5, 87.0, yc, "LN", fs=FS_S)
    ax.plot([87.0, 90.0], [yc, yc], color=GREY, lw=0.8, zorder=2)
    ax.plot([90.0, 90.0], [yc, LANES["I"]], color=GREY, lw=0.8, zorder=2)
arrow(90.0, 92.0, LANES["I"])
box(92.0, 101.0, LANES["I"], "Concat\n" + r"$3d$", fs=FS_S, h=BH + 3)
arrow(101.0, 103.5, LANES["I"])
box(103.5, 114.5, LANES["I"], "Mean pool\nover time", fs=FS_S, h=BH + 3)
arrow(114.5, 117.0, LANES["I"])
box(117.0, 124.5, LANES["I"], "MLP\nhead", fs=FS_S, h=BH + 3)
ax.annotate("", xy=(120.75, LANES["I"] - 8.0), xytext=(120.75, LANES["I"] - 5.0),
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8, shrinkA=0, shrinkB=0,
                            mutation_scale=6), zorder=2)
ax.text(120.75, LANES["I"] - 10.5, r"$\hat{C}$ (Ah), SOH", ha="center", va="center", fontsize=FS)

fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
fig.savefig(out_png, bbox_inches="tight", pad_inches=0.02, dpi=250)
print("saved", out_pdf, out_png)
