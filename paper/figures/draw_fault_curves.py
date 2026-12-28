"""Figure 6: degradation under synthetic step faults on the internal-resistance channel.
The main-text figure shows resistance only; current and voltage are in Table A12 (make_fault_tables.py).

Averaged over CS2_35/36/37 -- the three cells with no natural resistance
excursion, so every model starts from the same place and any divergence is the
injected fault alone. CS2_38 is excluded on purpose: there the synthetic fault
would compound the real one.

Reads outputs/metrics/fault_injection_test_{35,36,37}[_nograph].json and
averages the step faults over the three cells; writes fault_curves.pdf/.png.
    python paper/figures/draw_fault_curves.py
"""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({   # same typography as the other result figures
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
})

ROOT = Path(__file__).resolve().parents[2]   # project folder
MET = ROOT / "outputs" / "metrics"
OUT = Path(__file__).parent

MAGS = [1.0, 2.0, 4.0, 6.0, 8.0]
# Peak of the CS2_38 resistance excursion in training sigma, one value per training pair: 7.96, 8.40 and
# 8.91 (notebooks/Results.ipynb, section 18). Drawn as a band, since the peak depends on which two cells form the training set.
NATURAL = (7.96, 8.91)
# (key, label shown = model name used in the paper, colour, lw, z, group)
# per-channel models: solid lines; joint-stream models: dashed lines
SHOW = [
    ("Per-channel (proposed)", "Mamba (proposed)",   "#1b5e20", 2.6, 6, "pc"),
    ("Per-channel scalar R",   "Mamba, scalar R",    "#43a047", 1.4, 5, "pc"),
    ("Per-channel + mixer",    "Mamba + mixer",      "#81c784", 1.4, 5, "pc"),
    ("Per-channel GRU",        "GRU",                "#1565c0", 1.4, 5, "pc"),
    ("Per-channel LSTM",       "LSTM",               "#64b5f6", 1.4, 5, "pc"),
    ("Mamba (vanilla)",        "Mamba-2",            "#c62828", 1.3, 3, "joint"),
    ("Joint control 128",      "Control, width 128", "#6d4c41", 1.3, 3, "joint"),
    ("Joint control 192",      "Control, width 192", "#a1887f", 1.3, 3, "joint"),
    ("Dual State Separable",   "Separable dual-state", "#8e24aa", 1.3, 3, "joint"),
    ("GRU",                    "GRU",                "#ef6c00", 1.3, 3, "joint"),
    ("LSTM",                   "LSTM",               "#e6b800", 1.3, 3, "joint"),
    ("Transformer",            "Transformer",        "#757575", 1.3, 3, "joint"),
]
TITLES = {"R": "internal resistance", "I": "current", "V": "voltage"}
# key in SHOW -> (suffix of the per-cell JSON, model key in it; None = the only model in the file)
SOURCES = {
    "Per-channel (proposed)": ("_nograph", None),
    "Per-channel scalar R": ("", "Mamba_scalar_r"),
    "Per-channel + mixer": ("", "Mamba_graph"),
    "Per-channel GRU": ("", "PerChannel_GRU"),
    "Per-channel LSTM": ("", "PerChannel_LSTM"),
    "Mamba (vanilla)": ("", "Mamba"),
    "Joint control 128": ("_joint", None),
    "Joint control 192": ("_joint_wide", None),
    "Dual State Separable": ("", "Mamba_dual_state_separable"),
    "GRU": ("", "GRU"),
    "LSTM": ("", "LSTM"),
    "Transformer": ("", "Transformer"),
}
CLEAN_CELLS = ["35", "36", "37"]


def load_summary():
    """{channel: {key: {"base": RMSE, "1.0": RMSE, ...}}}, step faults, mean over CS2_35/36/37."""
    out = {ch: {} for ch in TITLES}
    for key, (suffix, model) in SOURCES.items():
        files = [json.loads((MET / f"fault_injection_test_{c}{suffix}.json").read_text())["models"]
                 for c in CLEAN_CELLS]
        rows = [f[model] if model else next(iter(f.values())) for f in files]
        for ch in TITLES:
            entry = {"base": mean(r["base_rmse"] for r in rows)}
            for m in MAGS:
                entry[f"{m:.1f}"] = mean(r["faults"][ch]["step"][f"{m:.1f}"] for r in rows)
            out[ch][key] = entry
    return out


def main():
    """Main-text figure: the resistance channel only. Current and voltage are in Table A12."""
    d = load_summary()
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    handles = {"pc": [], "joint": []}
    for key, label, colour, lw, z, group in SHOW:
        row = d["R"][key]
        xs = [0.0] + MAGS
        ys = [row["base"]] + [row[f"{m:.1f}"] for m in MAGS]
        ln, = ax.plot(xs, ys, marker="o", ms=3.0, lw=lw, color=colour, label=label, zorder=z,
                      ls="-" if group == "pc" else (0, (4, 2)))
        handles[group].append(ln)
    ax.axvspan(*NATURAL, color="0.93", lw=0, zorder=0)
    ax.annotate("peak of the\nCS2$\\_$38\nexcursion", xy=(NATURAL[0], 0.03), xytext=(-6, 0), textcoords="offset points",
                ha="right", va="center", fontsize=8, color="0.35")
    ax.set_yscale("log")
    ax.set_xlabel(r"step-fault magnitude on internal resistance [training $\sigma$]")
    ax.set_ylabel("test RMSE [Ah]")
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.set_xlim(-0.3, 9.2)
    kw = dict(frameon=False, fontsize=8, title_fontsize=8.4, alignment="left", loc="upper left")
    leg1 = ax.legend(handles=handles["pc"], title="per-channel streams (solid)",
                     bbox_to_anchor=(1.02, 1.0), **kw)
    ax.add_artist(leg1)
    ax.legend(handles=handles["joint"], title="one joint stream (dashed)",
              bbox_to_anchor=(1.02, 0.52), **kw)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fault_curves.{ext}", dpi=200, bbox_inches="tight")
    print("Wrote", OUT / "fault_curves.pdf")


if __name__ == "__main__":
    main()
