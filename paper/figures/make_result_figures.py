"""Results figures for the paper. Needs matplotlib + torch (no mamba_ssm):
    python paper/figures/make_result_figures.py --png

Reads outputs/ and data/cleaned/.

Produces, next to this script:
    fig_rmse_distribution.pdf   F2  NRMSE per (held-out cell, seed) for every main-text model
    fig_tracking_cs2_38.pdf     F3  per-cycle tracking + error on CS2_38 (from tracking_cs2_38.csv)
    fig_occlusion.pdf           F4  channel-occlusion delta-RMSE on the proposed model
    fig_adjacency.pdf           S1  mean row-softmax adjacency per layer, all with-mixer checkpoints
    fig_occlusion_all.pdf       F4b channel occlusion of every architecture on the CS2_38 combinations
    fig_faults.pdf              F6  synthetic sensor faults: NRMSE vs magnitude, per channel and fault type
Inputs are read only; nothing under outputs/ is modified.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]   # project folder
FIG = Path(__file__).resolve().parent
MET = ROOT / "outputs" / "metrics"
C_NOM = 1.1
PNG = "--png" in sys.argv   # also write PNG previews next to the PDFs

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
CELL_COL = {"35": "#7f7f7f", "36": "#4c72b0", "37": "#55a868", "38": "#c44e52"}
BLUE, RED, GREY = "#1f77b4", "#c44e52", "#555555"
# Peak of the CS2_38 resistance excursion in training sigma: 7.96, 8.40 and 8.91 over the three
# training pairs (notebooks/Results.ipynb, section 18). Only fig_faults (not in the paper) draws it; Figure 6 is draw_fault_curves.py.
NATURAL = 8.0


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    if PNG:
        fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ F2: distribution
def fig_distribution():
    """Every seed of every model of Table 4 that receives V, I and R (main comparison and controlled
    comparisons), grouped by how the channels enter: per-channel streams vs one joint stream."""
    ps = json.load(open(MET / "summary_per_testcell_per_seed.json"))
    side = {k: json.load(open(MET / f"graph_{k}_per_testcell.json")) for k in ("nograph", "joint", "joint_wide")}
    per_channel = [
        ("Mamba\n(proposed)", ("side", "nograph")),
        ("Mamba,\nscalar R", ("ps", "Per-channel Mamba (R scalar)")),
        ("Mamba\n+ mixer", ("ps", "Mamba Graph")),
        ("GRU", ("ps", "Per-channel GRU")),
        ("LSTM", ("ps", "Per-channel LSTM")),
    ]
    joint = [
        ("Mamba-2", ("ps", "Mamba")),
        ("Control,\nwidth 128", ("side", "joint")),
        ("Control,\nwidth 192", ("side", "joint_wide")),
        ("Separable\ndual-state", ("ps", "Mamba Dual State Separable")),
        ("GRU", ("ps", "GRU")), ("LSTM", ("ps", "LSTM")), ("Transformer", ("ps", "Transformer")),
    ]
    order = per_channel + joint
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    rng = np.random.default_rng(0)
    for i, (label, (src, key)) in enumerate(order):
        for cell in ["35", "36", "37", "38"]:
            if src == "side":
                vals = side[key]["per_seed"][f"test_{cell}"]["RMSE"]
            else:
                vals = [ps[s][f"test_{cell}"][key]["RMSE"] for s in sorted(ps)
                        if f"test_{cell}" in ps[s] and key in ps[s][f"test_{cell}"]]
            vals = 100 * np.asarray(vals) / C_NOM
            x = i + {"35": -0.24, "36": -0.08, "37": 0.08, "38": 0.24}[cell] + rng.uniform(-0.03, 0.03, len(vals))
            ax.scatter(x, vals, s=9, color=CELL_COL[cell], alpha=0.85, lw=0, zorder=3)
            ax.hlines(vals.mean(), x.mean() - 0.07, x.mean() + 0.07, color=CELL_COL[cell], lw=1.2, zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([l for l, _ in order], fontsize=7)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("NRMSE on held-out cell (%)")
    ax.set_ylim(0, 19)
    ax.set_yticks([0, 5, 10, 15])
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    for cell, col in CELL_COL.items():
        ax.scatter([], [], s=14, color=col, label=f"test CS2$\\_${cell}")
    # two columns, inside the per-channel group: the joint-stream points on CS2_38 reach about 17%
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.02, 0.93), frameon=False,
              handletextpad=0.2, columnspacing=1.0)
    nb = len(per_channel)
    ax.axvline(nb - 0.5, color="#bbbbbb", lw=0.6, ls=(0, (3, 3)))
    ax.text((nb - 1) / 2, 18.6, "per-channel streams", ha="center", va="top", fontsize=7.5, style="italic")
    ax.text(nb + (len(joint) - 1) / 2, 18.6, "one joint stream", ha="center", va="top", fontsize=7.5, style="italic")
    save(fig, "fig_rmse_distribution")


# ------------------------------------------------------------------ F3: tracking on CS2$\\_$38
def fig_tracking():
    data = np.genfromtxt(FIG / "tracking_cs2_38.csv", delimiter=",", names=True)
    cyc, y = data["cycle"], data["y_true"]
    names = data.dtype.names

    def stack(prefix):
        return np.vstack([data[n] for n in names if n.startswith(prefix)])

    P, G, M2 = stack("proposed__"), stack("gru__"), stack("mamba__")
    PURPLE = "#8172b3"
    import pandas as pd
    R38 = np.array([r[0] for r in pd.read_pickle(ROOT / "data/cleaned/CS2_38.pkl")["internal_resistance_Ohm"]])
    Rtr = np.concatenate([np.array([r[0] for r in pd.read_pickle(ROOT / f"data/cleaned/{c}.pkl")["internal_resistance_Ohm"]])
                          for c in ["CS2_35", "CS2_36"]])
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(6.3, 4.6), sharex=True,
                                     gridspec_kw={"height_ratios": [2.2, 1, 1], "hspace": 0.08})
    a1.plot(cyc, y, color="black", lw=1.2, label="measured", zorder=5)
    # joint-stream Mamba-2: mean only, no band, to keep the panel readable
    a1.plot(cyc, M2.mean(0), color=PURPLE, lw=0.8, label=f"Mamba-2 (joint stream), mean of {M2.shape[0]} seeds")
    for M, col, lab in [(G, RED, "GRU (joint stream)"), (P, BLUE, "per-channel Mamba (proposed)")]:
        a1.fill_between(cyc, M.min(0), M.max(0), color=col, alpha=0.18, lw=0)
        a1.plot(cyc, M.mean(0), color=col, lw=0.9, label=f"{lab}, mean of {M.shape[0]} seeds")
    a1.set_ylabel("Discharge capacity (Ah)")
    a1.set_ylim(0.2, 1.25)
    a1.axhline(C_NOM, color="#999999", lw=0.5, ls=(0, (3, 3)))
    a1.text(cyc[-1], C_NOM + 0.015, "rated 1.1 Ah", ha="right", va="bottom", fontsize=6.5, color="#777777")
    a1.legend(loc="lower left", bbox_to_anchor=(0.16, 0.0), frameon=False)
    a1.grid(lw=0.4, alpha=0.4)
    a2.plot(cyc, 100 * np.abs(M2.mean(0) - y) / C_NOM, color=PURPLE, lw=0.8)
    for M, col, lab in [(G, RED, "GRU"), (P, BLUE, "proposed")]:
        err = 100 * np.abs(M - y[None, :]) / C_NOM
        a2.fill_between(cyc, err.min(0), err.max(0), color=col, alpha=0.18, lw=0)
        a2.plot(cyc, err.mean(0), color=col, lw=0.9, label=lab)
    a2.set_ylabel("$|$error$|$ (% rated)")
    a2.set_ylim(0, 60)
    a2.grid(lw=0.4, alpha=0.4)
    a3.axhspan(Rtr.min(), Rtr.max(), color="#cccccc", alpha=0.5, lw=0, label="range in training cells (35, 36)")
    a3.plot(cyc, R38, color="#55a868", lw=0.9, label="CS2$\\_$38, measured")
    a3.set_ylabel("Internal\nresistance ($\\Omega$)")
    a3.set_xlabel("Cycle of the held-out cell CS2$\\_$38")
    a3.set_ylim(0.07, 0.19)
    a3.legend(loc="upper right", frameon=False, ncol=2)
    a3.grid(lw=0.4, alpha=0.4)
    a3.set_xlim(0, cyc[-1])
    save(fig, "fig_tracking_cs2_38")
    # numbers for the text: share of the squared error in the first 150 cycles
    for M, lab in [(G, "GRU"), (P, "proposed")]:
        se = (M.mean(0) - y) ** 2
        print(f"  {lab}: share of squared error in cycles 1-150 = {se[:150].sum()/se.sum():.2f}; "
              f"RMSE cycles 1-150 = {np.sqrt(se[:150].mean()):.4f} Ah, cycles 151+ = {np.sqrt(se[150:].mean()):.4f} Ah")


# ------------------------------------------------------------------ F4: occlusion
def fig_occlusion():
    occ = json.load(open(MET / "interpret_graph_nograph.json"))["occlusion"]
    ch = ["V", "I", "R"]
    labels = ["voltage", "current", "internal\nresistance"]
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    m = [100 * occ["all36"][c]["mean"] / C_NOM for c in ch]
    s = [100 * occ["all36"][c]["std"] / C_NOM for c in ch]
    ax.bar(range(3), m, yerr=s, color=["#1f77b4", "#c44e52", "#55a868"], width=0.55,
           error_kw=dict(lw=0.8, capsize=3, capthick=0.8), zorder=3)
    for i, c in enumerate(ch):
        for j, cell in enumerate(["35", "36", "37", "38"]):
            v = 100 * occ["per_cell"][cell][c]["mean"] / C_NOM
            ax.scatter(i - 0.18 + 0.12 * j, v, s=9, color="black", zorder=4, lw=0)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylabel("$\\Delta$NRMSE when occluded (%)")
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax.text(2.4, max(m) * 0.95, "bars: mean $\\pm$ std over\nall 51 trained instances\ndots: per test cell",
            ha="right", va="top", fontsize=6.3, color="#444444")
    save(fig, "fig_occlusion")


# ------------------------------------------------------------------ F4b: occlusion, all architectures, CS2_38
def fig_occlusion_all():
    base = json.load(open(MET / "occlusion_all_test_38.json"))
    # these files carry the stem's label ("Per-channel + mixer"); relabel them here
    side = {k: json.load(open(MET / f"occlusion_all_test_38_{k}.json"))["Per-channel + mixer"]
            for k in ("nograph", "joint", "joint_wide")}
    per_channel = [("Mamba\n(proposed)", side["nograph"]),
                   ("Mamba,\nscalar R", base["Per-channel Mamba (R scalar)"]),
                   ("Mamba\n+ mixer", base["Per-channel + mixer"]),
                   ("GRU", base["Per-channel GRU"]), ("LSTM", base["Per-channel LSTM"])]
    joint = [("Mamba-2", base["Mamba (vanilla)"]),
             ("Control,\nw. 128", side["joint"]), ("Control,\nw. 192", side["joint_wide"]),
             ("Separable\ndual-state", base["Mamba Dual State Separable"]),
             ("GRU", base["GRU"]), ("LSTM", base["LSTM"]), ("Trans-\nformer", base["Transformer"]),
             ("Mamba-2 +\nattention", base["Mamba with attention"])]
    rows = per_channel + joint
    nb = len(per_channel)
    k = 100 / C_NOM
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.8, 3.9), sharex=True,
                                 gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.12})
    x = np.arange(len(rows)); w = 0.32
    for ax, chans, cols, off in [(a1, ["V", "I"], ["#1f77b4", "#c44e52"], [-w / 2, w / 2]),
                                 (a2, ["R"], ["#55a868"], [0.0])]:
        for c, col, o in zip(chans, cols, off):
            m = [k * r[c]["mean"] for _, r in rows]; sd = [k * r[c]["std"] for _, r in rows]
            ax.bar(x + o, m, width=w if len(chans) > 1 else 0.5, yerr=sd, color=col, zorder=3,
                   error_kw=dict(lw=0.6, capsize=2, capthick=0.6), label={"V": "voltage", "I": "current", "R": "internal resistance"}[c])
        ax.axhline(0, color="black", lw=0.6, zorder=2)
        ax.grid(axis="y", lw=0.4, alpha=0.5)
        ax.axvline(nb - 0.5, color="#bbbbbb", lw=0.6, ls=(0, (3, 3)))
    a1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88), ncol=2)
    a2.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.02))
    a1.set_ylabel("$\\Delta$NRMSE (%)")
    a2.set_ylabel("$\\Delta$NRMSE (%)")
    # freezing R raises the error of most models on CS2_38 (lowest mean - std about -5)
    a1.set_ylim(-5, 60); a2.set_ylim(-9, 14)
    a1.text((nb - 1) / 2, 58, "per-channel streams", ha="center", va="top", fontsize=7.5, style="italic")
    a1.text(nb + (len(joint) - 1) / 2, 58, "one joint stream", ha="center", va="top", fontsize=7.5, style="italic")
    for i, (_, r) in enumerate(rows):   # one row of grey numbers along the bottom of the panel
        a2.text(i, -6.4, f"{k * r['base_rmse']:.1f}", ha="center", va="center", fontsize=6.3, color="#444444")
    a2.text(-0.45, -8.7, "grey numbers: NRMSE (%) of each model on CS2$\\_$38 before occlusion", ha="left", va="bottom", fontsize=6.3, color="#444444")
    a2.set_xticks(x); a2.set_xticklabels([n for n, _ in rows], fontsize=6.8)
    a2.set_xlim(-0.6, len(rows) - 0.4)
    save(fig, "fig_occlusion_all")


# ------------------------------------------------------------------ F6: synthetic sensor faults
FAULT_MODELS = [  # (label, key in the main JSON or None for the nograph JSON, colour, linestyle)
    ("Per-channel (proposed)", None, "#1f77b4", "-"),
    ("Per-channel + mixer", "Mamba_graph", "#1f77b4", (0, (3, 2))),
    ("Separable dual-state", "Mamba_dual_state_separable", "#8172b3", "-"),
    ("LSTM", "LSTM", "#7f7f7f", "-"),
    ("GRU", "GRU", "#c44e52", "-"),
    ("Mamba-2", "Mamba", "#55a868", "-"),
    ("Transformer", "Transformer", "#dd8452", "-"),
]


def load_faults(cells):
    """Mean NRMSE (%) over the given cells: {label: {ch: {kind: {mag: value}}}} plus base."""
    k = 100 / C_NOM
    out = {}
    for label, key, _, _ in FAULT_MODELS:
        acc = {}
        for cell in cells:
            main = json.load(open(MET / f"fault_injection_test_{cell}.json"))["models"]
            nog = json.load(open(MET / f"fault_injection_test_{cell}_nograph.json"))["models"]
            r = list(nog.values())[0] if key is None else main[key]
            acc.setdefault("base", []).append(k * r["base_rmse"])
            for ch in ["V", "I", "R"]:
                for kind, mags in r["faults"][ch].items():
                    for m, v in mags.items():
                        acc.setdefault((ch, kind, m), []).append(k * v)
        out[label] = {kk: float(np.mean(v)) for kk, v in acc.items()}
    return out


def fig_faults():
    ordinary = load_faults(["35", "36", "37"])
    mags = [1.0, 2.0, 4.0, 6.0, 8.0]
    kinds = ["step", "drift", "noise"]
    fig, axes = plt.subplots(3, 3, figsize=(6.3, 5.4), sharex=True)
    for i, kind in enumerate(kinds):
        for j, ch in enumerate(["V", "I", "R"]):
            ax = axes[i, j]
            for label, key, col, ls in FAULT_MODELS:
                d = ordinary[label]
                ys = [d[(ch, kind, f"{m:.1f}")] for m in mags]
                ax.plot([0] + mags, [d["base"]] + ys, color=col, ls=ls, lw=1.1 if key is None else 0.9,
                        marker="o", ms=2.2, label=label)
            ax.set_ylim(0, 65)
            ax.grid(lw=0.4, alpha=0.5)
            if i == 0:
                ax.set_title({"V": "voltage", "I": "current", "R": "internal resistance"}[ch])
            if j == 0:
                ax.set_ylabel(f"{kind}\nNRMSE (%)")
            if i == 2:
                ax.set_xlabel("fault magnitude (training $\\sigma$)")
            if ch == "R" and kind in ("step", "drift"):
                ax.axvline(NATURAL, color="#999999", lw=0.6, ls=(0, (2, 2)))
                if kind == "step":
                    ax.text(NATURAL - 0.2, 62, "CS2$\\_$38\nexcursion", ha="right", va="top", fontsize=6, color="#666666")
    axes[0, 0].legend(frameon=False, fontsize=6, loc="upper left", ncol=1)
    fig.subplots_adjust(hspace=0.12, wspace=0.18)
    save(fig, "fig_faults")

    # numbers for the text
    print("  --- mean over CS2_35/36/37, NRMSE % ---")
    for label, *_ in FAULT_MODELS:
        d = ordinary[label]
        print(f"  {label:24s} base {d['base']:5.2f} | R step 4/8: {d[('R','step','4.0')]:5.1f} {d[('R','step','8.0')]:5.1f} "
              f"| R drift 8: {d[('R','drift','8.0')]:5.1f} | R noise 1/8: {d[('R','noise','1.0')]:5.1f} {d[('R','noise','8.0')]:5.1f} "
              f"| R stuck {d[('R','stuck','0.0')]:5.1f} | I step 1/8: {d[('I','step','1.0')]:5.1f} {d[('I','step','8.0')]:5.1f} "
              f"| I drift 4: {d[('I','drift','4.0')]:5.1f} | I noise 1: {d[('I','noise','1.0')]:5.1f} | I stuck {d[('I','stuck','0.0')]:5.1f} "
              f"| V step 2: {d[('V','step','2.0')]:5.1f} | V noise 8: {d[('V','noise','8.0')]:5.1f} | V stuck {d[('V','stuck','0.0')]:5.1f}")
    hard = load_faults(["38"])
    print("  --- CS2_38 only ---")
    for label, *_ in FAULT_MODELS:
        d = hard[label]
        print(f"  {label:24s} base {d['base']:5.2f} | R step 8: {d[('R','step','8.0')]:5.1f} | R drift 8: {d[('R','drift','8.0')]:5.1f} | R stuck {d[('R','stuck','0.0')]:5.1f} | I step 1: {d[('I','step','1.0')]:5.1f}")


# ------------------------------------------------------------------ S1: adjacency
def fig_adjacency():
    import torch
    files = sorted(glob.glob(str(ROOT / "outputs/trained_models/manual_batch_*/seed_*/Mamba_graph_best.pt")))
    if not files:
        print("fig_adjacency needs the trained weights (outputs/trained_models)")
        return
    per_layer = [[] for _ in range(4)]
    for f in files:
        sd = torch.load(f, map_location="cpu", weights_only=True)
        for l in range(4):
            per_layer[l].append(torch.softmax(sd[f"blocks.{l}.graph_mixer.adj"], dim=-1).numpy())
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.85))
    for l, ax in enumerate(axes):
        A = np.stack(per_layer[l]); mean, std = A.mean(0), A.std(0)
        ax.imshow(mean, cmap="Greys", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{mean[i, j]:.2f}\n$\\pm${std[i, j]:.3f}", ha="center", va="center",
                        fontsize=6.3, color="white" if mean[i, j] > 0.5 else "black")
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(["V", "I", "R"]); ax.set_yticklabels(["V", "I", "R"])
        ax.set_title(f"layer {l + 1}")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("target channel $i$")
    # place the caption line just below the tick labels (square panels leave empty figure height)
    y0 = min(ax.get_position().y0 for ax in axes)
    fig.text(0.5, y0 - 0.13, "source channel $j$   (entries: mean $\\pm$ std of row-softmax($\\mathbf{A}$)$_{ij}$ over "
             f"{len(files)} trained instances)", ha="center", va="top", fontsize=7)
    save(fig, "fig_adjacency")


if __name__ == "__main__":
    if "--only-dist" in sys.argv:
        fig_distribution()
        sys.exit()
    if "--only-adjacency" in sys.argv:
        fig_adjacency()
        sys.exit()
    if "--only-occlusion" in sys.argv:
        fig_occlusion_all()
        sys.exit()
    if "--only-tracking" in sys.argv:
        fig_tracking()
        sys.exit()
    fig_distribution()
    fig_tracking()
    fig_occlusion()
    fig_occlusion_all()
    fig_faults()
    fig_adjacency()
