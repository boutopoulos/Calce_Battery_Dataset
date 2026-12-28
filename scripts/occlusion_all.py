"""Per-channel occlusion for every architecture.

For each checkpoint: baseline test RMSE, then RMSE with one channel frozen to its
per-channel training mean (in scaled space). Delta-RMSE = reliance on that channel.
Inference only; no training.

  python scripts/occlusion_all.py [--cells test_38] [--models GRU LSTM ...]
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

root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root))
from src.models.LSTM import LSTM_model
from src.models.GRU import GRU_model
from src.models.Transformer import Transformer_model
from src.models.Mamba import Mamba_model
from src.models.Mamba_attention import MambaAttention_model
from src.models.Mamba_dual_state import MambaDualState_model
from src.models.Mamba_dual_state_separable import MambaDualStateSeparable_model
from src.models.Mamba_latent_graph import MambaLatentGraph_model
from src.models.Mamba_graph import MambaGraph_model
from src.models.PerChannel_RNN import PerChannelRNN_model
from src.models.Mamba_scalar_r import MambaScalarR_model, PerChannelMamba_model
from src.models.Simple_baselines import MLP_model, CNN1d_model
from src.models.channel_select import wrap_channels

from dotenv import load_dotenv
import os
load_dotenv()
from src.utils.paths import PROJECT_ROOT, OUTPUTS, DATA_CLEANED as DATA
TRAINED = OUTPUTS / "trained_models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHANNELS = ["V", "I", "R"]


def build(cfg):
    """Rebuild a model from its training-time config snapshot (same dispatch as
    train.py), including the input-channel selection."""
    return wrap_channels(_build_core(cfg), cfg)


def _build_core(cfg):
    n = cfg["name"]
    c = cfg
    if n == "LSTM":
        return LSTM_model(input_dim=c["input_size"], hidden_dim=c["hidden_size"],
            num_layers=c["num_layers"], dropout=c["dropout"], reg_layers=c["reg_layers"],
            reg_neurons=c["reg_neurons"], bidirectional=c["bidirectional"],
            attn_type=c["attn_type"], skip_connections=c["skip_connections"],
            use_pooling=c["use_pooling"])
    if n == "GRU":
        return GRU_model(input_dim=c["input_size"], hidden_dim=c["hidden_size"],
            num_layers=c["num_layers"], dropout=c["dropout"], reg_layers=c["reg_layers"],
            reg_neurons=c["reg_neurons"], bidirectional=c["bidirectional"],
            attn_type=c["attn_type"], skip_connections=c["skip_connections"],
            use_pooling=c["use_pooling"])
    if n == "Transformer":
        return Transformer_model(input_dim=c["input_size"], d_model=c["d_model"],
            nhead=c["n_head"], num_layers=c["num_layers"], dropout=c["dropout"],
            dim_feedforward=c["dim_feedforward"], reg_layers=c["reg_layers"],
            reg_neurons=c["reg_neurons"], pool=c["pool"])
    if n == "Mamba":
        return Mamba_model(input_dim=c["input_size"], d_model=c["d_model"],
            n_layers=c["n_layers"], dropout=c["dropout"], d_state=c["d_state"],
            d_conv=c["d_conv"], expand=c["expand"], headdim=c.get("headdim", 64), chunk_size=c.get("chunk_size", 256), reg_layers=c["reg_layers"],
            reg_neurons=c["reg_neurons"], attn_type=c["attn_type"],
            skip_connections=c["skip_connections"], use_pooling=c["use_pooling"])
    if n == "Mamba_attention":
        return MambaAttention_model(input_dim=c["input_size"], d_model=c["d_model"],
            n_layers=c["n_layers"], dropout=c["dropout"], d_state=c["d_state"],
            d_conv=c["d_conv"], expand=c["expand"], headdim=c.get("headdim", 64), chunk_size=c.get("chunk_size", 256), reg_layers=c["reg_layers"],
            reg_neurons=c["reg_neurons"], attn_type=c["attn_type"],
            use_pooling=c["use_pooling"])
    if n in ("Mamba_dual_state", "Mamba_dual_state_separable"):
        cls = (MambaDualState_model if n == "Mamba_dual_state"
               else MambaDualStateSeparable_model)
        return cls(input_dim=c["input_size"], d_model=c["d_model"],
            num_layers=c["num_layers"], d_state_short=c["d_state_short"],
            d_state_long=c["d_state_long"], d_conv=c["d_conv"], expand=c["expand"], headdim=c.get("headdim", 64), chunk_size=c.get("chunk_size", 256),
            dropout=c["dropout"], attn_type=c["attn_type"],
            reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"],
            use_pooling=c["use_pooling"])
    if n == "Mamba_latent_graph":
        return MambaLatentGraph_model(input_dim=c["input_size"], d_model=c["d_model"],
            num_layers=c["num_layers"], d_state=c["d_state"], d_conv=c["d_conv"],
            expand=c["expand"], headdim=c.get("headdim", 64), chunk_size=c.get("chunk_size", 256), dropout=c["dropout"], attn_type=c["attn_type"],
            reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"],
            use_pooling=c["use_pooling"])
    if n == "Mamba_graph":
        return MambaGraph_model(input_dim=c["input_size"], d_model=c["d_model"],
            n_layers=c["n_layers"], d_state=c["d_state"], d_conv=c["d_conv"],
            expand=c["expand"], headdim=c.get("headdim", 64), chunk_size=c.get("chunk_size", 256), dropout=c["dropout"], attn_type=c["attn_type"],
            reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"],
            use_pooling=c["use_pooling"], use_graph=c.get("use_graph", True),
            channel_mode=c.get("channel_mode", "independent"))
    if n in ("PerChannel_GRU", "PerChannel_LSTM"):
        return PerChannelRNN_model(cell=n.split("_")[1], input_dim=c["input_size"],
            hidden_dim=c["hidden_size"], num_layers=c["num_layers"], dropout=c["dropout"],
            reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"],
            bidirectional=c["bidirectional"], use_pooling=c["use_pooling"])
    if n == "Mamba_scalar_r":
        return MambaScalarR_model(input_dim=c["input_size"], d_per_ch=c["d_per_ch"],
            n_layers=c["n_layers"], d_state=c["d_state"], d_conv=c["d_conv"],
            expand=c["expand"], headdim=c.get("headdim", 64), chunk_size=c.get("chunk_size", 256), dropout=c["dropout"], reg_layers=c["reg_layers"],
            reg_neurons=c["reg_neurons"], use_pooling=c["use_pooling"])
    if n == "Mamba_perchannel":
        return PerChannelMamba_model(input_dim=c["input_size"], d_per_ch=c["d_per_ch"],
            n_layers=c["n_layers"], d_state=c["d_state"], d_conv=c["d_conv"],
            expand=c["expand"], headdim=c.get("headdim", 64), chunk_size=c.get("chunk_size", 256), dropout=c["dropout"], reg_layers=c["reg_layers"],
            reg_neurons=c["reg_neurons"], use_pooling=c["use_pooling"])
    if n == "MLP":
        return MLP_model(input_dim=c["input_size"], seq_len=c["seq_len"],
            hidden=tuple(c["hidden"]), dropout=c["dropout"],
            reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"])
    if n == "CNN1d":
        return CNN1d_model(input_dim=c["input_size"], channels=c["channels_conv"],
            kernel=c["kernel"], dilations=tuple(c["dilations"]), dropout=c["dropout"],
            reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"])
    raise KeyError(n)


STEMS = {  # checkpoint stem -> display name
    "LSTM": "LSTM", "GRU": "GRU", "Transformer": "Transformer", "Mamba": "Mamba (vanilla)",
    "Mamba_attention": "Mamba with attention", "Mamba_graph": "Per-channel + mixer",
    "Mamba_dual_state": "Mamba Dual State",
    "Mamba_dual_state_separable": "Mamba Dual State Separable",
    "Mamba_latent_graph": "Mamba Latent Graph",
    "PerChannel_GRU": "Per-channel GRU", "PerChannel_LSTM": "Per-channel LSTM",
    "Mamba_scalar_r": "Per-channel Mamba (R scalar)",
}


def test_cell(split):
    return "test_" + re.search(r"test_(\d+)$", split).group(1)


def rmse(model, X, y, scaler_y):
    with torch.no_grad():
        p = model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    p = scaler_y.inverse_transform(np.asarray(p).reshape(-1, 1)).ravel()
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["test_38"])
    ap.add_argument("--models", nargs="+", default=list(STEMS))
    ap.add_argument("--prefix", default="manual_",
                    help="manual_ for the 9 main models, manual_nograph_ for the proposed one")
    args = ap.parse_args()

    acc = defaultdict(lambda: defaultdict(list))   # model -> channel -> [dRMSE]
    base_acc = defaultdict(list)
    for stem in args.models:
        for ck in sorted(glob.glob(str(TRAINED / f"{args.prefix}batch_*" / "seed_*" / f"{stem}_best.pt"))):
            ck = Path(ck)
            split = ck.parent.parent.name.replace(args.prefix, "")
            if test_cell(split) not in args.cells:
                continue
            cfg = json.loads((ck.parent / f"{stem}_best.json").read_text())
            m = build(cfg).to(DEVICE)
            sd = torch.load(ck, map_location=DEVICE)
            m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd.items()})
            m.eval()

            sdir = DATA / split
            sy = joblib.load(sdir / "scalers" / "scaler_cap.pkl")
            Xt = np.load(sdir / "test" / "X_test_scaled.npy")
            yt = sy.inverse_transform(np.load(sdir / "test" / "y_test_scaled.npy").reshape(-1, 1)).ravel()
            Xtr = np.load(sdir / "train" / "X_train_scaled.npy")

            base = rmse(m, Xt, yt, sy)
            base_acc[stem].append(base)
            for c, ch in enumerate(CHANNELS):
                Xo = Xt.copy()
                Xo[:, :, c] = Xtr[:, :, c].mean()
                acc[stem][ch].append(rmse(m, Xo, yt, sy) - base)
            del m
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\nOcclusion ΔRMSE (Ah) on {', '.join(args.cells)} — mean ± std over checkpoints")
    print(f"{'Model':<24}{'n':>3}{'base':>9}" + "".join(f"{('Δ'+c):>16}" for c in CHANNELS))
    out = {}
    for stem in args.models:
        if stem not in acc:
            continue
        name = STEMS.get(stem, stem)
        row = f"{name:<24}{len(base_acc[stem]):>3}{statistics.mean(base_acc[stem]):>9.4f}"
        out[name] = {"base_rmse": statistics.mean(base_acc[stem]), "n": len(base_acc[stem])}
        for ch in CHANNELS:
            v = acc[stem][ch]
            mu, sd_ = statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)
            row += f"{mu:>9.4f} ±{sd_:<6.4f}"
            out[name][ch] = {"mean": round(mu, 6), "std": round(sd_, 6)}
        print(row)

    # the variant prefix has to be in the name, otherwise a second run with a
    # different --prefix silently overwrites the first one's results
    tag = "" if args.prefix == "manual_" else "_" + args.prefix.rstrip("_").replace("manual_", "")
    p = (OUTPUTS / "metrics" /
         f"occlusion_all_{'_'.join(args.cells)}{tag}.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {p}")


if __name__ == "__main__":
    main()
