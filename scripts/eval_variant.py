"""Evaluate the models that live outside the main post-processing: the models
trained without the resistance or on voltage only, the mixer with a sharper
initialisation, the MLP and the 1D-CNN.

Same aggregation as scripts/eval_graph_variants.py and aggregate_metrics.py: per
seed, the mean over the three validation rotations of each test cell; then the
mean +/- std over seeds. Writes outputs/metrics/<out> with "per_cell",
"per_seed" and "params", the format normalize_metrics.py merges.

  python scripts/eval_variant.py --variant noR_gru
  python scripts/eval_variant.py --all          # every variant with checkpoints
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
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             root_mean_squared_error)

root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root))
from scripts.occlusion_all import build  # noqa: E402
from src.utils.paths import OUTPUTS, DATA_CLEANED as DATA  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEST_RE = re.compile(r"__test_(\d+)$")
METRICS = ["MSE", "RMSE", "MAE", "R2"]

# key: (checkpoint dir prefix, checkpoint stem, label, output json)
VARIANTS = {
    "noR_perchannel": ("manual_noR_", "Mamba_perchannel", "Per-channel Mamba (V+I)", "variant_noR_perchannel_per_testcell.json"),
    "noR_sep": ("manual_noR_", "Mamba_dual_state_separable", "Separable dual-state Mamba (V+I)", "variant_noR_sep_per_testcell.json"),
    "noR_lstm": ("manual_noR_", "LSTM", "LSTM (V+I)", "variant_noR_lstm_per_testcell.json"),
    "noR_gru": ("manual_noR_", "GRU", "GRU (V+I)", "variant_noR_gru_per_testcell.json"),
    "noR_mamba": ("manual_noR_", "Mamba", "Mamba-2 (V+I)", "variant_noR_mamba_per_testcell.json"),
    "noR_transformer": ("manual_noR_", "Transformer", "Transformer (V+I)", "variant_noR_transformer_per_testcell.json"),
    "Vonly_perchannel": ("manual_Vonly_", "Mamba_perchannel", "Per-channel Mamba (V only)", "variant_Vonly_perchannel_per_testcell.json"),
    "Vonly_gru": ("manual_Vonly_", "GRU", "GRU (V only)", "variant_Vonly_gru_per_testcell.json"),
    "sharp": ("manual_sharp_", "Mamba_graph", "Per-channel Mamba + mixer (sharp init)", "variant_sharp_per_testcell.json"),
    "mlp": ("manual_", "MLP", "MLP", "variant_mlp_per_testcell.json"),
    "cnn1d": ("manual_", "CNN1d", "1D-CNN", "variant_cnn1d_per_testcell.json"),
}


def test_cell(split):
    m = TEST_RE.search(split)
    return m.group(1) if m else None


def evaluate(model, split):
    sd = DATA / split
    sy = joblib.load(sd / "scalers" / "scaler_cap.pkl")
    X = np.load(sd / "test" / "X_test_scaled.npy")
    y = sy.inverse_transform(np.load(sd / "test" / "y_test_scaled.npy").reshape(-1, 1)).ravel()
    with torch.no_grad():
        p = model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    p = sy.inverse_transform(p.reshape(-1, 1)).ravel()
    return {"MSE": float(mean_squared_error(y, p)), "RMSE": float(root_mean_squared_error(y, p)),
            "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))}


def run(key):
    prefix, stem, label, outname = VARIANTS[key]
    ckpts = sorted(glob.glob(str(OUTPUTS / "trained_models" / f"{prefix}batch_*" / "seed_*" / f"{stem}_best.pt")))
    if not ckpts:
        print(f"[{key}] no checkpoints under {prefix}batch_*/seed_*/{stem}_best.pt -- skipped")
        return
    nparams = None
    acc = defaultdict(lambda: defaultdict(list))  # seed -> test_cell -> [metrics per rotation]
    for ck in ckpts:
        ck = Path(ck)
        split = ck.parent.parent.name.replace(prefix, "")
        cfg = json.loads((ck.parent / f"{stem}_best.json").read_text())
        model = build(cfg).to(DEVICE)
        sd = torch.load(ck, map_location=DEVICE)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd.items()})
        model.eval()
        if nparams is None:
            nparams = sum(p.numel() for p in model.parameters())
        acc[ck.parent.name][f"test_{test_cell(split)}"].append(evaluate(model, split))
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    percell = defaultdict(lambda: defaultdict(list))
    for seed in acc:
        for cell in acc[seed]:
            for m in METRICS:
                percell[cell][m].append(statistics.mean(d[m] for d in acc[seed][cell]))
    per_cell = {cell: {m: {"mean": round(statistics.mean(v), 6),
                           "std": round(statistics.stdev(v) if len(v) > 1 else 0.0, 6)}
                       for m, v in percell[cell].items()} for cell in percell}
    per_seed = {cell: {m: [round(v, 6) for v in vals] for m, vals in percell[cell].items()}
                for cell in percell}
    out = {"label": label, "variant": key, "params": nparams, "n_checkpoints": len(ckpts),
           "per_cell": per_cell, "per_seed": per_seed, "seeds": sorted(acc)}
    (OUTPUTS / "metrics").mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "metrics" / outname).write_text(json.dumps(out, indent=2))
    rm = "  ".join(f"{c}: {per_cell[c]['RMSE']['mean']:.4f}" for c in sorted(per_cell))
    print(f"[{key}] {label}: {len(ckpts)} checkpoints, {nparams:,} params | RMSE {rm} -> {outname}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not args.all and not args.variant:
        ap.error("give --variant or --all")
    for key in (VARIANTS if args.all else [args.variant]):
        run(key)


if __name__ == "__main__":
    main()
