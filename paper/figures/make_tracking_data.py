"""Dump per-cycle test predictions on the held-out CS2_38 for the paper's tracking figure.

Needs mamba_ssm and a GPU:
    python paper/figures/make_tracking_data.py

Split: batch_35_36__val_37__test_38 (train 35+36, val 37, test 38), all seeds present.
Models: the proposed per-channel Mamba without mixer (manual_nograph_*), the same with the
mixer (manual_*), the GRU (the joint-stream baseline discussed in Section 4.2) and the plain
joint-stream Mamba-2.
Writes tracking_cs2_38.csv next to this script with columns:
    cycle, y_true, <model>__seed_<n> ...   (capacity in Ah)
Inference only; nothing is trained and nothing under outputs/ is modified.
"""
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]   # project folder
sys.path.insert(0, str(ROOT))
from src.models.GRU import GRU_model  # noqa: E402
from src.models.Mamba import Mamba_model  # noqa: E402

spec = importlib.util.spec_from_file_location("egs", ROOT / "scripts" / "eval_graph_variants.py")
egs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(egs)

SPLIT = "batch_35_36__val_37__test_38"
DEVICE = egs.DEVICE
OUT = Path(__file__).resolve().parent / "tracking_cs2_38.csv"


def strip(sd):
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


def load_gru(ckpt_dir):
    cfg = json.loads((ckpt_dir / "GRU_best.json").read_text())
    m = GRU_model(
        input_dim=cfg["input_size"], hidden_dim=cfg["hidden_size"],
        num_layers=cfg["num_layers"], dropout=cfg["dropout"],
        reg_layers=cfg["reg_layers"], reg_neurons=cfg["reg_neurons"],
        bidirectional=cfg["bidirectional"],
        attn_type=None if str(cfg["attn_type"]).lower() == "none" else cfg["attn_type"],
        skip_connections=cfg["skip_connections"], use_pooling=cfg["use_pooling"],
    ).to(DEVICE)
    m.load_state_dict(strip(torch.load(ckpt_dir / "GRU_best.pt", map_location=DEVICE)))
    m.eval()
    return m


def load_mamba(ckpt_dir):
    """The plain (joint-stream) Mamba-2 of the main comparison."""
    cfg = json.loads((ckpt_dir / "Mamba_best.json").read_text())
    m = Mamba_model(
        input_dim=cfg["input_size"], d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        dropout=cfg["dropout"], d_state=cfg["d_state"], d_conv=cfg["d_conv"], expand=cfg["expand"],
        headdim=cfg.get("headdim", 64), chunk_size=cfg.get("chunk_size", 256),
        reg_layers=cfg["reg_layers"], reg_neurons=cfg["reg_neurons"],
        attn_type=None if str(cfg["attn_type"]).lower() == "none" else cfg["attn_type"],
        skip_connections=cfg["skip_connections"], use_pooling=cfg["use_pooling"],
    ).to(DEVICE)
    m.load_state_dict(strip(torch.load(ckpt_dir / "Mamba_best.pt", map_location=DEVICE)))
    m.eval()
    return m


def predict(model, X, sy):
    with torch.no_grad():
        p = model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    return sy.inverse_transform(p.reshape(-1, 1)).ravel()


def main():
    sd = egs.DATA / SPLIT
    sy = joblib.load(sd / "scalers" / "scaler_cap.pkl")
    X = np.load(sd / "test" / "X_test_scaled.npy")
    y = sy.inverse_transform(np.load(sd / "test" / "y_test_scaled.npy").reshape(-1, 1)).ravel()

    cols = {"cycle": np.arange(1, len(y) + 1), "y_true": y}
    seeds = sorted(p.name for p in (ROOT / "outputs" / "trained_models" / f"manual_nograph_{SPLIT}").glob("seed_*"))
    for seed in seeds:
        nog_dir = ROOT / "outputs" / "trained_models" / f"manual_nograph_{SPLIT}" / seed
        full_dir = ROOT / "outputs" / "trained_models" / f"manual_{SPLIT}" / seed
        m = egs.load_model(nog_dir / "Mamba_graph_best.pt", nog_dir / "Mamba_graph_best.json")
        cols[f"proposed__{seed}"] = predict(m, X, sy)
        if (full_dir / "Mamba_graph_best.pt").exists():
            m = egs.load_model(full_dir / "Mamba_graph_best.pt", full_dir / "Mamba_graph_best.json")
            cols[f"with_mixer__{seed}"] = predict(m, X, sy)
        if (full_dir / "GRU_best.pt").exists():
            cols[f"gru__{seed}"] = predict(load_gru(full_dir), X, sy)
        if (full_dir / "Mamba_best.pt").exists():
            cols[f"mamba__{seed}"] = predict(load_mamba(full_dir), X, sy)
        print(seed, "done", flush=True)

    names = list(cols)
    arr = np.column_stack([cols[k] for k in names])
    np.savetxt(OUT, arr, delimiter=",", header=",".join(names), comments="", fmt="%.6f")
    print("wrote", OUT, arr.shape)
    for k in names[2:]:
        rmse = float(np.sqrt(np.mean((cols[k] - y) ** 2)))
        print(f"  {k:28s} RMSE {rmse:.4f} Ah")


if __name__ == "__main__":
    main()
