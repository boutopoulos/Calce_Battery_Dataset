"""Interpretability for Graph Mamba — Analyses A + B (no retraining).

A. Learned 3x3 V/I/R adjacency (mechanism, white-box) via get_normalized_adjacencies().
   A[i,j] = contribution of source channel j to target channel i's representation
   (row = receiver, col = sender; rows softmax-sum to 1). Channels ordered V, I, R (R = internal resistance).

B. Per-channel occlusion Delta-RMSE (importance, channel->SOH): set each channel to its
   per-channel training mean (scaled space) and measure the rise in test RMSE. Larger
   Delta-RMSE => the model relies on that channel more for SOH.

Both aggregated across all checkpoints of the variant AND per held-out test cell. Runs in the container (torch / mamba_ssm / GPU).

Outputs:
  outputs/metrics/interpret_graph.json
  outputs/figures/interpret/adjacency.png
  outputs/figures/interpret/occlusion.png
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import root_mean_squared_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root))
from src.models.Mamba_graph import MambaGraph_model  # noqa: E402

CHANNELS = ["V", "I", "R"]  # V=voltage, I=current, R=internal resistance
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from src.utils.paths import OUTPUTS, DATA_CLEANED as DATA  # noqa: E402
TRAINED = OUTPUTS / "trained_models"
TEST_RE = re.compile(r"__test_(\d+)$")


def test_cell(split_name):
    m = TEST_RE.search(split_name)
    return m.group(1) if m else None


def load_model(ckpt_path, cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    model = MambaGraph_model(
        input_dim=cfg["input_size"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        d_state=cfg["d_state"],
        d_conv=cfg["d_conv"],
        expand=cfg["expand"],
        headdim=cfg.get("headdim", 64),
        chunk_size=cfg.get("chunk_size", 256),
        dropout=cfg["dropout"],
        attn_type=cfg["attn_type"],
        reg_layers=cfg["reg_layers"],
        reg_neurons=cfg["reg_neurons"],
        use_pooling=cfg["use_pooling"],
        use_graph=cfg.get("use_graph", True),
        channel_mode=cfg.get("channel_mode", "independent"),
    ).to(DEVICE)
    sd = torch.load(ckpt_path, map_location=DEVICE)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
    return model


def predict_rmse(model, X, y_true, scaler_y):
    with torch.no_grad():
        p = model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    p = scaler_y.inverse_transform(p.reshape(-1, 1)).ravel()
    return float(root_mean_squared_error(y_true, p))


def agg_adj(items):
    """items: list of [L x (3x3)] -> (mean, std) each (L,3,3)."""
    arr = np.stack([np.stack(layers) for layers in items])  # (N, L, 3, 3)
    return arr.mean(0), arr.std(0)


def agg_occ(items):
    """items: list of {channel: dRMSE} -> {channel: {mean, std}}."""
    return {
        ch: {
            "mean": float(np.mean([d[ch] for d in items])),
            "std": float(np.std([d[ch] for d in items])),
        }
        for ch in CHANNELS
    }


VARIANTS = {
    "full":    ("manual_", "Graph Mamba (551K, with mixer)"),
    # the proposed model
    "nograph": ("manual_nograph_", "Graph Mamba (534K, no mixer)"),
    # the mixer started at 5 * identity (~0.99 on the diagonal)
    "sharp":   ("manual_sharp_", "Graph Mamba (551K, with mixer, sharp init)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="full")
    ap.add_argument("--suffix", default="",
                    help="Appended to the output filenames, e.g. _nograph")
    args = ap.parse_args()
    prefix, label = VARIANTS[args.variant]
    suffix = args.suffix or ("" if args.variant == "full" else f"_{args.variant}")

    ckpts = sorted(
        glob.glob(str(TRAINED / f"{prefix}batch_*" / "seed_*" / "Mamba_graph_best.pt"))
    )
    if not ckpts:
        raise SystemExit(f"No checkpoints under {prefix}batch_*/seed_*/")
    print(f"Found {len(ckpts)} checkpoints -- {label} -- on {DEVICE}")

    adj_all = []  # (cell, [L x 3x3])
    occ_all = []  # (cell, {ch: dRMSE})

    for i, ck in enumerate(ckpts, 1):
        ck = Path(ck)
        seed_dir = ck.parent
        split = seed_dir.parent.name.replace(prefix, "")
        cell = test_cell(split)
        model = load_model(ck, seed_dir / "Mamba_graph_best.json")

        # --- A: adjacency ---
        adjs = [np.asarray(a) for a in model.get_normalized_adjacencies()]
        if adjs:  # empty for the no-mixer ablation -- there is no graph to report
            adj_all.append((cell, adjs))

        # --- B: occlusion ---
        split_dir = DATA / split
        scaler_y = joblib.load(split_dir / "scalers" / "scaler_cap.pkl")
        X_test = np.load(split_dir / "test" / "X_test_scaled.npy")
        y_test = scaler_y.inverse_transform(
            np.load(split_dir / "test" / "y_test_scaled.npy").reshape(-1, 1)
        ).ravel()
        X_train = np.load(split_dir / "train" / "X_train_scaled.npy")
        ch_mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)

        base = predict_rmse(model, X_test, y_test, scaler_y)
        d = {}
        for c, name in enumerate(CHANNELS):
            Xo = X_test.copy()
            Xo[:, :, c] = ch_mean[c]
            d[name] = predict_rmse(model, Xo, y_test, scaler_y) - base
        occ_all.append((cell, d))

        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [{i}/{len(ckpts)}] {split}  base_rmse={base:.4f}")

    has_adj = bool(adj_all)
    if not has_adj:
        print("\nAnalysis A (adjacency): skipped -- this variant has no graph mixer.")
    n_layers = len(adj_all[0][1]) if has_adj else 0
    cells = sorted(set(c for c, _ in occ_all))

    # ---- aggregate ----
    adj_mean_all, adj_std_all = (
        agg_adj([a for _, a in adj_all]) if has_adj else ([], [])
    )
    adj_per_cell = {}
    for cell in (cells if has_adj else []):
        m, s = agg_adj([a for c, a in adj_all if c == cell])
        adj_per_cell[cell] = {"mean": m.tolist(), "std": s.tolist(),
                              "n": sum(1 for c, _ in adj_all if c == cell)}

    occ_all_agg = agg_occ([d for _, d in occ_all])
    occ_per_cell = {cell: agg_occ([d for c, d in occ_all if c == cell]) for cell in cells}

    offdiag = [float(1 - np.trace(adj_mean_all[layer]) / 3) for layer in range(n_layers)]

    out = {
        "n_checkpoints": len(ckpts),
        "channels": CHANNELS,
        "adjacency": {
            "note": "A[i,j] = contribution of source channel j to target channel i; rows sum to 1",
            "all36": ({"mean": adj_mean_all.tolist(), "std": adj_std_all.tolist()}
                      if has_adj else None),
            "per_cell": adj_per_cell,
            "offdiag_mass_per_layer_all36": offdiag,
        },
        "occlusion": {
            "note": "Delta-RMSE when a channel is set to its training mean; larger = more important for SOH",
            "all36": occ_all_agg,
            "per_cell": occ_per_cell,
        },
    }
    outdir = OUTPUTS / "metrics"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"interpret_graph{suffix}.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {outdir / f'interpret_graph{suffix}.json'}")

    # ---- Fig A: adjacency heatmaps (only exists when there is a mixer) ----
    figdir = OUTPUTS / "figures" / "interpret"
    figdir.mkdir(parents=True, exist_ok=True)
    if has_adj:
      fig, axes = plt.subplots(1, n_layers, figsize=(4 * n_layers, 4))
      axes = np.atleast_1d(axes)
      im = None
      for layer in range(n_layers):
          ax = axes[layer]
          M = adj_mean_all[layer]
          im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
          ax.set_xticks(range(3)); ax.set_xticklabels(CHANNELS)
          ax.set_yticks(range(3)); ax.set_yticklabels(CHANNELS)
          ax.set_xlabel("source (sender)"); ax.set_ylabel("target (receiver)")
          ax.set_title(f"Layer {layer + 1}")
          for r in range(3):
              for cc in range(3):
                  ax.text(cc, r, f"{M[r, cc]:.2f}", ha="center", va="center",
                          color="white" if M[r, cc] < 0.5 else "black")
      fig.colorbar(im, ax=list(axes), fraction=0.02)
      fig.suptitle("Graph Mamba — learned V/I/R adjacency (mean over 36 runs)")
      fig.savefig(figdir / f"adjacency{suffix}.png", dpi=200, bbox_inches="tight")
      plt.close(fig)

    # ---- Fig B: occlusion bar chart ----
    fig, ax = plt.subplots(figsize=(5, 4))
    means = [occ_all_agg[c]["mean"] for c in CHANNELS]
    stds = [occ_all_agg[c]["std"] for c in CHANNELS]
    ax.bar(CHANNELS, means, yerr=stds, capsize=5,
           color=["#4C78A8", "#F58518", "#E45756"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Δ RMSE when channel occluded")
    ax.set_xlabel("Health indicator")
    ax.set_title("Graph Mamba — per-channel occlusion (importance to SOH)")
    fig.savefig(figdir / f"occlusion{suffix}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote figures to {figdir}/")

    # ---- console summary ----
    print("\n=== Gate check: off-diagonal mass per layer (all 36) ===")
    for layer, x in enumerate(offdiag):
        tag = "non-trivial coupling" if x > 0.1 else "NEAR-IDENTITY (boring)"
        print(f"  layer {layer + 1}: {x:.3f}   {tag}")
    print("\n=== Occlusion ΔRMSE (all 36, higher = more important for SOH) ===")
    for c in sorted(CHANNELS, key=lambda k: -occ_all_agg[k]["mean"]):
        print(f"  {c}: {occ_all_agg[c]['mean']:+.4f} ± {occ_all_agg[c]['std']:.4f}")


if __name__ == "__main__":
    main()
