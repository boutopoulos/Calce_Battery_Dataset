import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import json
import argparse
import torch
from sklearn.metrics import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)
import sys
import os
import yaml
import numpy as np
from dotenv import load_dotenv
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import logging


root_path = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(root_path))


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
from src.models.Mamba_scalar_r import MambaScalarR_model

# ================================================================#
load_dotenv()
from src.utils.paths import PROJECT_ROOT, DATA_CLEANED, OUTPUTS
from src.utils.paths import CONFIG_PATH as config_path
# ================================================================#


_log_dir = OUTPUTS / "logs"
_log_dir.mkdir(parents=True, exist_ok=True)
_log_file = _log_dir / "postprocessing.log"

_logger = logging.getLogger()
_logger.handlers.clear()
_logger.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
_sh = logging.StreamHandler()
_sh.setFormatter(_fmt)
_fh = logging.FileHandler(_log_file)
_fh.setFormatter(_fmt)
_logger.addHandler(_sh)
_logger.addHandler(_fh)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.info(device)


class PostProcessing:
    def __init__(self, name, seed=None):
        self.results = {}
        self.name = name
        self.seed = seed

        split_dir = DATA_CLEANED / name
        self.scaler_dir = split_dir / "scalers"
        self.train_dir  = split_dir / "train"
        self.val_dir    = split_dir / "val"
        self.test_dir   = split_dir / "test"

        # Data is identical across seeds; only the weights and their
        # metrics/figures live under a per-seed subdir.
        seed_sub = f"seed_{seed}" if seed is not None else None

        base_trained = OUTPUTS / "trained_models" / f"manual_{name}"
        self.trained_path = base_trained / seed_sub if seed_sub else base_trained

        base_metrics = OUTPUTS / "metrics" / name
        self.outputs_metrics = base_metrics / seed_sub if seed_sub else base_metrics

        base_fig = OUTPUTS / "figures" / name
        self.outputs_fig = base_fig / seed_sub if seed_sub else base_fig

        self._load_data()
        self._lstm()
        self._gru()
        self._transformer()
        self._mamba()
        self._mamba_attention()
        self._mamba_dual()
        self._mamba_dual_separable()
        self._mamba_latent_graph()
        self._mamba_graph()
        self._per_channel_rnn("GRU")
        self._per_channel_rnn("LSTM")
        self._mamba_scalar_r()
        self._save_metrics()
        self._plot()

    def _inv(self, arr):
        """Inverse-transform a (N,) or (N, 1) scaled target back to SoH."""
        arr = np.asarray(arr).reshape(-1, 1)
        return self.scaler_y.inverse_transform(arr).ravel()

    def _load_data(self):
        logging.info(f"Loading data for split method: {self.name}")
        try:
            self.scaler_y = joblib.load(self.scaler_dir / "scaler_cap.pkl")
        except FileNotFoundError as e:
            logging.error(f"File (Scaler) Not Found Error: {e}")
            raise
        try:
            self.y_train = self._inv(np.load(self.train_dir / "y_train_scaled.npy"))
            self.y_val = self._inv(np.load(self.val_dir / "y_val_scaled.npy"))
            self.X_test = np.load(self.test_dir / "X_test_scaled.npy")
            self.y_test = self._inv(np.load(self.test_dir / "y_test_scaled.npy"))
        except Exception as e:
            logging.error(f"Error loading the data: {e}")
            raise

    def _load_checkpoint(self, path):
        state_dict = torch.load(path, map_location=device)
        return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}

    def _model_cfg(self, yaml_name, ckpt_stem):
        """Return a config dict ({'model': {...}}) for rebuilding a model.

        Prefers the hyperparameter snapshot saved next to the checkpoint at
        train time ({ckpt_stem}_best.json) so the architecture always matches
        the saved weights. Falls back to the live config/*.yaml (runs
        with no snapshot). This decouples post-processing from any later edits
        to the YAML configs.
        """
        snap = self.trained_path / f"{ckpt_stem}_best.json"
        if snap.exists():
            with open(snap, "r") as f:
                return {"model": json.load(f)}
        with open(config_path / yaml_name, "r") as f:
            return yaml.safe_load(f)

    def _safe_load(self, model, ckpt_path, label):
        """Load weights into model, skipping (not crashing) on a mismatch.

        A mismatch means the rebuilt architecture differs from the saved
        weights — a stale checkpoint whose hyperparameters aren't recorded in a
        {stem}_best.json snapshot and no longer match the live YAML config.
        Retrain the model (which now writes a snapshot) to include it.

        A *missing* checkpoint is skipped just as quietly: the grid is
        deliberately partial whenever extra seeds are run for a subset of the
        architectures (e.g. the CS2_38 seed top-up), and aggregate_metrics.py
        globs whatever exists rather than assuming a full grid.
        """
        try:
            model.load_state_dict(self._load_checkpoint(ckpt_path))
            return True
        except FileNotFoundError:
            logging.info(
                f"Skipping {label}: no checkpoint at '{ckpt_path.name}' "
                f"(not trained for this split/seed)."
            )
            return False
        except RuntimeError as e:
            logging.warning(
                f"Skipping {label}: checkpoint '{ckpt_path.name}' does not match "
                f"the rebuilt architecture (stale checkpoint / no matching "
                f"snapshot). Retrain to include it.\n{e}"
            )
            return False

    def metrics(self, pred, test, name):
        pred = np.asarray(pred).ravel()
        test = np.asarray(test).ravel()

        # sklearn convention is (y_true, y_pred); R^2 is not symmetric.
        mse = mean_squared_error(test, pred)
        rmse = root_mean_squared_error(test, pred)
        mae = mean_absolute_error(test, pred)
        r2 = r2_score(test, pred)

        logging.info(f"{name} results:")
        logging.info(f"MSE : {mse:.4f}")
        logging.info(f"RMSE : {rmse:.4f}")
        logging.info(f"MAE : {mae:.4f}")
        logging.info(f"R^2 : {r2:.4f}")
        logging.info("=================================\n")

        self.results[name] = {
            "MSE": float(mse),
            "RMSE": float(rmse),
            "MAE": float(mae),
            "R2": float(r2),
        }

    def _lstm(self):
        config = self._model_cfg("lstm_params.yaml", "LSTM")

        lstm = LSTM_model(
            input_dim=config["model"]["input_size"],
            hidden_dim=config["model"]["hidden_size"],
            num_layers=config["model"]["num_layers"],
            dropout=config["model"]["dropout"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            bidirectional=config["model"]["bidirectional"],
            attn_type=config["model"]["attn_type"],
            skip_connections=config["model"]["skip_connections"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)

        if not self._safe_load(lstm, self.trained_path / "LSTM_best.pt", "LSTM"):
            return

        lstm.eval()
        with torch.no_grad():
            lstm_pred = (
                lstm(torch.tensor(self.X_test, dtype=torch.float32, device=device))
                .cpu()
                .numpy()
            )

        lstm_pred = np.reshape(lstm_pred, (-1, 1))
        self.lstm_pred = self.scaler_y.inverse_transform(lstm_pred).ravel()

        self.metrics(self.lstm_pred, self.y_test, "LSTM")

    def _gru(self):
        config = self._model_cfg("gru_params.yaml", "GRU")

        gru = GRU_model(
            input_dim=config["model"]["input_size"],
            hidden_dim=config["model"]["hidden_size"],
            num_layers=config["model"]["num_layers"],
            dropout=config["model"]["dropout"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            bidirectional=config["model"]["bidirectional"],
            attn_type=config["model"]["attn_type"],
            skip_connections=config["model"]["skip_connections"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)

        if not self._safe_load(gru, self.trained_path / "GRU_best.pt", "GRU"):
            return

        gru.eval()
        with torch.no_grad():
            gru_pred = (
                gru(torch.tensor(self.X_test, dtype=torch.float32, device=device))
                .cpu()
                .numpy()
            )

        gru_pred = np.reshape(gru_pred, (-1, 1))
        self.gru_pred = self.scaler_y.inverse_transform(gru_pred).ravel()
        self.metrics(self.gru_pred, self.y_test, "GRU")

    def _transformer(self):
        config = self._model_cfg("transformer_params.yaml", "Transformer")

        transformer = Transformer_model(
            input_dim=config["model"]["input_size"],
            d_model=config["model"]["d_model"],
            nhead=config["model"]["n_head"],
            num_layers=config["model"]["num_layers"],
            dim_feedforward=config["model"]["dim_feedforward"],
            dropout=config["model"]["dropout"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            pool=config["model"]["pool"],
        ).to(device)

        if not self._safe_load(
            transformer, self.trained_path / "Transformer_best.pt", "Transformer"
        ):
            return

        transformer.eval()
        with torch.no_grad():
            transformer_pred = (
                transformer(
                    torch.tensor(self.X_test, dtype=torch.float32, device=device)
                )
                .cpu()
                .numpy()
            )

        transformer_pred = np.reshape(transformer_pred, (-1, 1))
        self.transformer_pred = self.scaler_y.inverse_transform(
            transformer_pred
        ).ravel()
        self.metrics(self.transformer_pred, self.y_test, "Transformer")

    def _mamba(self):
        config = self._model_cfg("mamba_params.yaml", "Mamba")

        mamba = Mamba_model(
            input_dim=config["model"]["input_size"],
            d_model=config["model"]["d_model"],
            n_layers=config["model"]["n_layers"],
            dropout=config["model"]["dropout"],
            d_state=config["model"]["d_state"],
            d_conv=config["model"]["d_conv"],
            expand=config["model"]["expand"],
            headdim=config["model"].get("headdim", 64),
            chunk_size=config["model"].get("chunk_size", 256),
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            attn_type=config["model"]["attn_type"],
            skip_connections=config["model"]["skip_connections"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)

        if not self._safe_load(mamba, self.trained_path / "Mamba_best.pt", "Mamba"):
            return
        mamba.eval()
        with torch.no_grad():
            mamba_pred = (
                mamba(torch.tensor(self.X_test, dtype=torch.float32, device=device))
                .cpu()
                .numpy()
            )
        mamba_pred = np.reshape(mamba_pred, (-1, 1))
        self.mamba_pred = self.scaler_y.inverse_transform(mamba_pred).ravel()
        self.metrics(self.mamba_pred, self.y_test, "Mamba")

    def _mamba_attention(self):
        config = self._model_cfg("mamba_attention.yaml", "Mamba_attention")

        mamba_attention = MambaAttention_model(
            input_dim=config["model"]["input_size"],
            d_model=config["model"]["d_model"],
            n_layers=config["model"]["n_layers"],
            dropout=config["model"]["dropout"],
            d_state=config["model"]["d_state"],
            d_conv=config["model"]["d_conv"],
            expand=config["model"]["expand"],
            headdim=config["model"].get("headdim", 64),
            chunk_size=config["model"].get("chunk_size", 256),
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            attn_type=config["model"]["attn_type"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)

        if not self._safe_load(
            mamba_attention,
            self.trained_path / "Mamba_attention_best.pt",
            "Mamba with attention",
        ):
            return
        mamba_attention.eval()
        with torch.no_grad():
            mamba_attention_pred = (
                mamba_attention(
                    torch.tensor(self.X_test, dtype=torch.float32, device=device)
                )
                .cpu()
                .numpy()
            )
        mamba_attention_pred = np.reshape(mamba_attention_pred, (-1, 1))
        self.mamba_attention_pred = self.scaler_y.inverse_transform(
            mamba_attention_pred
        ).ravel()
        self.metrics(self.mamba_attention_pred, self.y_test, "Mamba with attention")

    # ------------------------------------------------------------------ #
    #   Experimental Mamba variants (skipped if not yet trained)          #
    # ------------------------------------------------------------------ #
    def _eval_and_store(self, model, ckpt, label, attr):
        if not self._safe_load(model, ckpt, label):
            return
        model.eval()
        with torch.no_grad():
            pred = (
                model(torch.tensor(self.X_test, dtype=torch.float32, device=device))
                .cpu()
                .numpy()
            )
        pred = self.scaler_y.inverse_transform(np.reshape(pred, (-1, 1))).ravel()
        setattr(self, attr, pred)
        self.metrics(pred, self.y_test, label)

    def _mamba_dual(self):
        ckpt = self.trained_path / "Mamba_dual_state_best.pt"
        if not ckpt.exists():
            logging.warning(f"Skipping Mamba Dual State (no checkpoint): {ckpt}")
            return
        config = self._model_cfg("mamba_dual_state_params.yaml", "Mamba_dual_state")
        model = MambaDualState_model(
            input_dim=config["model"]["input_size"],
            d_model=config["model"]["d_model"],
            num_layers=config["model"]["num_layers"],
            d_state_short=config["model"]["d_state_short"],
            d_state_long=config["model"]["d_state_long"],
            d_conv=config["model"]["d_conv"],
            expand=config["model"]["expand"],
            headdim=config["model"].get("headdim", 64),
            chunk_size=config["model"].get("chunk_size", 256),
            dropout=config["model"]["dropout"],
            attn_type=config["model"]["attn_type"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)
        self._eval_and_store(model, ckpt, "Mamba Dual State", "mamba_dual_pred")

    def _mamba_dual_separable(self):
        ckpt = self.trained_path / "Mamba_dual_state_separable_best.pt"
        if not ckpt.exists():
            logging.warning(
                f"Skipping Mamba Dual State Separable (no checkpoint): {ckpt}"
            )
            return
        config = self._model_cfg(
            "mamba_dual_state_separable_params.yaml", "Mamba_dual_state_separable"
        )
        model = MambaDualStateSeparable_model(
            input_dim=config["model"]["input_size"],
            d_model=config["model"]["d_model"],
            num_layers=config["model"]["num_layers"],
            d_state_short=config["model"]["d_state_short"],
            d_state_long=config["model"]["d_state_long"],
            d_conv=config["model"]["d_conv"],
            expand=config["model"]["expand"],
            headdim=config["model"].get("headdim", 64),
            chunk_size=config["model"].get("chunk_size", 256),
            dropout=config["model"]["dropout"],
            attn_type=config["model"]["attn_type"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)
        self._eval_and_store(
            model, ckpt, "Mamba Dual State Separable", "mamba_dual_separable_pred"
        )

    def _mamba_latent_graph(self):
        ckpt = self.trained_path / "Mamba_latent_graph_best.pt"
        if not ckpt.exists():
            logging.warning(f"Skipping Mamba Latent Graph (no checkpoint): {ckpt}")
            return
        config = self._model_cfg(
            "mamba_latent_graph_params.yaml", "Mamba_latent_graph"
        )
        model = MambaLatentGraph_model(
            input_dim=config["model"]["input_size"],
            d_model=config["model"]["d_model"],
            num_layers=config["model"]["num_layers"],
            d_state=config["model"]["d_state"],
            d_conv=config["model"]["d_conv"],
            expand=config["model"]["expand"],
            headdim=config["model"].get("headdim", 64),
            chunk_size=config["model"].get("chunk_size", 256),
            dropout=config["model"]["dropout"],
            attn_type=config["model"]["attn_type"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)
        self._eval_and_store(
            model, ckpt, "Mamba Latent Graph", "mamba_latent_graph_pred"
        )

    def _mamba_graph(self):
        ckpt = self.trained_path / "Mamba_graph_best.pt"
        if not ckpt.exists():
            logging.warning(f"Skipping Mamba Graph (no checkpoint): {ckpt}")
            return
        config = self._model_cfg("mamba_graph_params.yaml", "Mamba_graph")
        model = MambaGraph_model(
            input_dim=config["model"]["input_size"],
            d_model=config["model"]["d_model"],
            n_layers=config["model"]["n_layers"],
            d_state=config["model"]["d_state"],
            d_conv=config["model"]["d_conv"],
            expand=config["model"]["expand"],
            headdim=config["model"].get("headdim", 64),
            chunk_size=config["model"].get("chunk_size", 256),
            dropout=config["model"]["dropout"],
            attn_type=config["model"]["attn_type"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)
        self._eval_and_store(model, ckpt, "Mamba Graph", "mamba_graph_pred")

    # Rebuilt only from the snapshot saved next to the checkpoint.
    def _per_channel_rnn(self, cell):
        stem = f"PerChannel_{cell}"
        ckpt = self.trained_path / f"{stem}_best.pt"
        if not ckpt.exists():
            return
        c = self._model_cfg(f"{cell.lower()}_perchannel_params.yaml", stem)["model"]
        model = PerChannelRNN_model(
            cell=cell, input_dim=c["input_size"], hidden_dim=c["hidden_size"],
            num_layers=c["num_layers"], dropout=c["dropout"],
            reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"],
            bidirectional=c["bidirectional"], use_pooling=c["use_pooling"],
        ).to(device)
        self._eval_and_store(model, ckpt, f"Per-channel {cell}", f"pc_{cell.lower()}_pred")

    def _mamba_scalar_r(self):
        ckpt = self.trained_path / "Mamba_scalar_r_best.pt"
        if not ckpt.exists():
            return
        c = self._model_cfg("mamba_scalar_r_params.yaml", "Mamba_scalar_r")["model"]
        model = MambaScalarR_model(
            input_dim=c["input_size"], d_per_ch=c["d_per_ch"], n_layers=c["n_layers"],
            d_state=c["d_state"], d_conv=c["d_conv"], expand=c["expand"], headdim=c.get("headdim", 64), chunk_size=c.get("chunk_size", 256),
            dropout=c["dropout"], reg_layers=c["reg_layers"],
            reg_neurons=c["reg_neurons"], use_pooling=c["use_pooling"],
        ).to(device)
        self._eval_and_store(model, ckpt, "Per-channel Mamba (R scalar)", "scalar_r_pred")

    def _save_metrics(self):
        self.outputs_metrics.mkdir(parents=True, exist_ok=True)
        path = self.outputs_metrics / "metrics.json"
        with open(path, "w") as f:
            json.dump(self.results, f, indent=2)
        logging.info(f"Saved metrics to {path}")

    # ------------------------------------------------------------------ #
    #                              Plotting                               #
    # ------------------------------------------------------------------ #
    def _model_preds(self):
        # (label, attribute, marker). Variants whose checkpoint was missing never
        # set their attribute, so getattr(..., None) filters them out cleanly.
        registry = [
            ("LSTM", "lstm_pred", "o"),
            ("GRU", "gru_pred", "*"),
            ("Transformer", "transformer_pred", "s"),
            ("Mamba", "mamba_pred", "^"),
            ("Mamba Attention", "mamba_attention_pred", "v"),
            ("Mamba Dual State", "mamba_dual_pred", "D"),
            ("Mamba Dual State Separable", "mamba_dual_separable_pred", "P"),
            ("Mamba Latent Graph", "mamba_latent_graph_pred", "X"),
            ("Mamba Graph", "mamba_graph_pred", "h"),
            ("Per-channel GRU", "pc_gru_pred", "<"),
            ("Per-channel LSTM", "pc_lstm_pred", ">"),
            ("Per-channel Mamba (R scalar)", "scalar_r_pred", "d"),
        ]
        return [
            (label, getattr(self, attr), mk)
            for label, attr, mk in registry
            if getattr(self, attr, None) is not None
        ]

    def _plot(self):
        y_true = np.asarray(self.y_test).ravel()
        x = np.arange(len(y_true))
        xlabel = (
            "Cycle (held-out test cell)"
            if self.name.startswith("batch_")
            else "Test sample index"
        )
        self._plot_sequence_and_scatter(
            x,
            xlabel=xlabel,
            suptitle=f"SoH predictions — {self.name}",
        )

    def _plot_sequence_and_scatter(self, x, xlabel, suptitle):
        """Shared figure: left = SoH tracking over `x`, right = pred vs true."""
        y_true = np.asarray(self.y_test).ravel()

        fig, (ax_seq, ax_sc) = plt.subplots(1, 2, figsize=(18, 6))

        # --- Left: SoH tracking ---
        ax_seq.plot(
            x, y_true, label="True", color="black", linewidth=2.5, zorder=10
        )
        for nm, pred, mk in self._model_preds():
            ax_seq.plot(
                x,
                np.asarray(pred).ravel(),
                label=nm,
                linewidth=1.0,
                marker=mk,
                markersize=3,
                alpha=0.8,
            )
        ax_seq.set_xlabel(xlabel)
        ax_seq.set_ylabel("SoH")
        ax_seq.set_title("SoH tracking")
        ax_seq.grid(alpha=0.3)
        ax_seq.legend(fontsize=8, ncol=2)

        # --- Right: predicted vs true ---
        lo = float(y_true.min())
        hi = float(y_true.max())
        for nm, pred, mk in self._model_preds():
            p = np.asarray(pred).ravel()
            ax_sc.scatter(y_true, p, s=8, alpha=0.4, label=nm, marker=mk)
            lo = min(lo, float(p.min()))
            hi = max(hi, float(p.max()))
        ax_sc.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax_sc.set_xlabel("True SoH")
        ax_sc.set_ylabel("Predicted SoH")
        ax_sc.set_title("Predicted vs True")
        ax_sc.grid(alpha=0.3)
        ax_sc.legend(fontsize=8)

        fig.suptitle(suptitle, fontsize=14)
        fig.tight_layout()
        self.outputs_fig.mkdir(parents=True, exist_ok=True)
        out = self.outputs_fig / "architectures_comparison.png"
        fig.savefig(out, dpi=300)
        logging.info(f"Saved figure to {out}")
        plt.close(fig)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        type=str,
        default="2_1_1",
        choices=["2_1_1", "70_20_10"],
        help="Split method to post-process",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed subdir to post-process (matches train --seed); omit for flat layout.",
    )
    args = parser.parse_args()
    PostProcessing(args.split, seed=args.seed)
