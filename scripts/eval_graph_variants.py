"""Evaluate the variants of the Mamba_graph class: the proposed model (without the
mixer) and the two joint-stream controls.

Reads <prefix><split>/seed_*/Mamba_graph_best.pt, computes per-test-cell RMSE/MAE
with the same aggregation as scripts/aggregate_metrics.py (per-seed mean over the 3
validation rotations, then mean +/- std over the seeds), and prints a side-by-side with
models of outputs/metrics/summary_per_testcell_seedmean.json.
"""
import argparse
import glob
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root))
from src.models.Mamba_graph import MambaGraph_model  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from src.utils.paths import OUTPUTS, DATA_CLEANED as DATA  # noqa: E402
TEST_RE = re.compile(r"__test_(\d+)$")
METRICS = ["MSE", "RMSE", "MAE", "R2"]


def test_cell(s):
    m = TEST_RE.search(s)
    return m.group(1) if m else None


def load_model(ckpt, cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    m = MambaGraph_model(
        input_dim=cfg["input_size"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        d_state=cfg["d_state"], d_conv=cfg["d_conv"], expand=cfg["expand"], headdim=cfg.get("headdim", 64), chunk_size=cfg.get("chunk_size", 256),
        dropout=cfg["dropout"], attn_type=cfg["attn_type"],
        reg_layers=cfg["reg_layers"], reg_neurons=cfg["reg_neurons"],
        use_pooling=cfg["use_pooling"],
        # the ablation checkpoints were built without the mixer;
        # the snapshot records it, so the shapes always match.
        use_graph=cfg.get("use_graph", True),
        channel_mode=cfg.get("channel_mode", "independent"),
    ).to(DEVICE)
    sd = torch.load(ckpt, map_location=DEVICE)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    m.load_state_dict(sd)
    m.eval()
    return m


def evaluate(model, split):
    sd = DATA / split
    sy = joblib.load(sd / "scalers" / "scaler_cap.pkl")
    X = np.load(sd / "test" / "X_test_scaled.npy")
    y = sy.inverse_transform(
        np.load(sd / "test" / "y_test_scaled.npy").reshape(-1, 1)
    ).ravel()
    with torch.no_grad():
        p = model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    p = sy.inverse_transform(p.reshape(-1, 1)).ravel()
    return {"MSE": float(mean_squared_error(y, p)),
            "RMSE": float(root_mean_squared_error(y, p)),
            "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p))}


VARIANTS = {
    # key: (checkpoint dir prefix, label, output json, reference columns)
    # The proposed model: per-channel streams without the cross-channel mixer,
    # next to the model with the mixer and the plain joint-stream Mamba-2.
    "nograph": ("manual_nograph_", "Graph-nomixer", "graph_nograph_per_testcell.json",
                [("Mamba Graph", "Graph full"), ("Mamba", "Mamba vanilla")]),
    # Controlled comparison: the per-channel model with its
    # three streams replaced by ONE joint stream, everything else unchanged.
    # "joint" is parameter-matched (d=128, 550K); "joint_wide" is width-matched
    # (d=192, the same readout dimension as the per-channel model, 1.12M).
    "joint": ("manual_joint_", "Joint-stream (controlled, 550K)",
              "graph_joint_per_testcell.json",
              [("Mamba Graph", "Graph full"), ("Mamba", "Mamba vanilla")]),
    "joint_wide": ("manual_joint_wide_", "Joint-stream (controlled, wide, 1.12M)",
                   "graph_joint_wide_per_testcell.json",
                   [("Mamba Graph", "Graph full"), ("Mamba", "Mamba vanilla")]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="nograph")
    args = ap.parse_args()
    prefix, label, outname, refcols = VARIANTS[args.variant]

    ckpts = sorted(glob.glob(str(
        OUTPUTS / "trained_models" / f"{prefix}batch_*" / "seed_*"
        / "Mamba_graph_best.pt"
    )))
    if not ckpts:
        raise SystemExit(f"No checkpoints under {prefix}batch_*/seed_*/")
    print(f"Found {len(ckpts)} {label} checkpoints on {DEVICE}")

    nparams = None
    acc = defaultdict(lambda: defaultdict(list))  # seed -> test_cell -> [per-combo metrics]
    for ck in ckpts:
        ck = Path(ck)
        seed = ck.parent.name
        split = ck.parent.parent.name.replace(prefix, "")
        model = load_model(ck, ck.parent / "Mamba_graph_best.json")
        if nparams is None:
            nparams = sum(p.numel() for p in model.parameters())
        acc[seed][f"test_{test_cell(split)}"].append(evaluate(model, split))
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # per-seed per-cell mean, then per-cell mean +/- std over seeds
    percell = defaultdict(lambda: defaultdict(list))
    for seed in acc:
        for cell in acc[seed]:
            for mname in METRICS:
                percell[cell][mname].append(
                    statistics.mean([d[mname] for d in acc[seed][cell]])
                )
    variant_stats = {
        cell: {
            m: {"mean": round(statistics.mean(v), 6),
                "std": round(statistics.stdev(v) if len(v) > 1 else 0.0, 6)}
            for m, v in percell[cell].items()
        }
        for cell in percell
    }

    ref = json.loads(
        (OUTPUTS / "metrics" / "summary_per_testcell_seedmean.json").read_text()
    )
    cells = sorted(variant_stats)

    def avg(getter):
        return sum(getter(c) for c in cells) / len(cells)

    print(f"\n{label} params: {nparams:,}   (Graph full = 551,597)")
    print("\nRMSE per held-out test cell  (mean +/- std over seeds)")
    hdr = f"{'cell':>8} | {label:>16}" + "".join(f" | {n:>16}" for _, n in refcols)
    print(hdr); print("-" * len(hdr))
    for c in cells:
        gs = variant_stats[c]["RMSE"]
        row = f"{c:>8} | {gs['mean']:.4f} +/- {gs['std']:.4f}"
        for key, _ in refcols:
            r = ref[c][key]["RMSE"]
            row += f" | {r['mean']:.4f} +/- {r['std']:.4f}"
        print(row)
    print("-" * len(hdr))
    row = f"{'AVG':>8} | {avg(lambda c: variant_stats[c]['RMSE']['mean']):>16.4f}"
    for key, _ in refcols:
        row += f" | {avg(lambda c, k=key: ref[c][k]['RMSE']['mean']):>16.4f}"
    print(row)

    # per-seed values too, for paired comparisons at the (test cell, seed) level
    per_seed = {
        cell: {m: [round(v, 6) for v in vals] for m, vals in percell[cell].items()}
        for cell in percell
    }
    out = {"params": nparams, "variant": args.variant,
           "per_cell": variant_stats, "per_seed": per_seed,
           "seeds": sorted(acc)}
    (OUTPUTS / "metrics" / outname).write_text(json.dumps(out, indent=2))
    print(f"\nWrote outputs/metrics/{outname}")


if __name__ == "__main__":
    main()
