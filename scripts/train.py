import warnings
import os
import sys
import yaml
import time
import logging
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from dotenv import load_dotenv
import gc

root_path = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root_path))
from src.models.LSTM import LSTM_model
from src.models.GRU import GRU_model
from src.models.Transformer import Transformer_model, WarmUpCosineSchedule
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
from src.utils.trainer import set_seed, Datahandler, Trainer
from src.utils.paths import OUTPUTS


sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

load_dotenv()
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", ".")).resolve()

_logger = logging.getLogger()
_logger.handlers.clear()
_logger.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
_sh = logging.StreamHandler()
_sh.setFormatter(_fmt)
_logger.addHandler(_sh)

# -------------------------------------------------------------------------------#
def load_config(config_path):

    full_path = Path(config_path).resolve()
    # Check if it exists to give a better error message
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Config file not found at: {full_path}")

    with open(full_path, "r") as f:
        return yaml.safe_load(f)


# -------------------------------------------------------------------------------#
def get_optimizer(model, config):
    opt_name = config["optimizer"]["type"]
    lr = float(config["optimizer"]["learning_rate"])
    wd = float(config["optimizer"]["weight_decay"])

    if opt_name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


# -------------------------------------------------------------------------------#
def get_scheduler(optimizer, config):
    sched_name = config["scheduler"]["type"]

    if sched_name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["scheduler"]["T_max"],
            eta_min=float(config["scheduler"]["eta_min"]),
        )

    elif sched_name == "ReduceLROnPlateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config["scheduler"]["factor"],
            patience=config["scheduler"]["patience"],
        )

    elif sched_name == "WarmUpCosineSchedule":
        return WarmUpCosineSchedule(
            optimizer,
            warmup_steps=config["scheduler"]["warmup_steps"],
            T_max=config["scheduler"]["T_max"],
        )

    else:
        raise ValueError(f"Scheduler type {sched_name} not supported")


# =================================================================#
def main(args):
    start_time = time.time()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    # torch.set_float32_matmul_precision('high')
    config = load_config(args.config)
    config.setdefault("training", {})["seed"] = args.seed

    model_name = config["model"]["name"]
    split = config["split_method"]["approach"]
    # train.py is the manual entrypoint; the optuna runner should use "optuna".
    _log_dir = OUTPUTS / "logs" / "manual" / split
    _log_dir.mkdir(parents=True, exist_ok=True)
    _fh = logging.FileHandler(_log_dir / f"{model_name}.log")
    _fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logging.getLogger().addHandler(_fh)

    set_seed(args.seed)
    logging.info(f"Seed: {args.seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Device: {device}")

    train_loader, val_loader = Datahandler(config).get_dataloaders(device)

    model_type = config["model"]["name"]

    # ----Specify the model----#
    if model_type == "LSTM":
        model = LSTM_model(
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
    elif model_type == "GRU":
        model = GRU_model(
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
    elif model_type == "Transformer":
        model = Transformer_model(
            input_dim=config["model"]["input_size"],
            d_model=config["model"]["d_model"],
            nhead=config["model"]["n_head"],
            num_layers=config["model"]["num_layers"],
            dropout=config["model"]["dropout"],
            dim_feedforward=config["model"]["dim_feedforward"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            pool=config["model"]["pool"],
        ).to(device)
    elif model_type == "Mamba":
        model = Mamba_model(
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
        
    elif model_type == "Mamba_attention":
        model = MambaAttention_model(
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
        
    elif model_type == "Mamba_dual_state":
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

    elif model_type == "Mamba_dual_state_separable":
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

    elif model_type == "Mamba_latent_graph":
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

    elif model_type == "Mamba_graph":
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
            # .get() keeps every existing config working unchanged; only the
            # ablation config sets this to false.
            use_graph=config["model"].get("use_graph", True),
            channel_mode=config["model"].get("channel_mode", "independent"),
            # initial scale of the adjacency logits (5.0 in the sharp-init config)
            adj_init_scale=config["model"].get("adj_init_scale", 1.0),
        ).to(device)

    elif model_type in ("PerChannel_GRU", "PerChannel_LSTM"):
        # The recurrent baselines in per-channel form.
        model = PerChannelRNN_model(
            cell=model_type.split("_")[1],
            input_dim=config["model"]["input_size"],
            hidden_dim=config["model"]["hidden_size"],
            num_layers=config["model"]["num_layers"],
            dropout=config["model"]["dropout"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            bidirectional=config["model"]["bidirectional"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)

    elif model_type == "Mamba_scalar_r":
        # Resistance as a scalar feature, V/I streams unchanged.
        model = MambaScalarR_model(
            input_dim=config["model"]["input_size"],
            d_per_ch=config["model"]["d_per_ch"],
            n_layers=config["model"]["n_layers"],
            d_state=config["model"]["d_state"],
            d_conv=config["model"]["d_conv"],
            expand=config["model"]["expand"],
            headdim=config["model"].get("headdim", 64),
            chunk_size=config["model"].get("chunk_size", 256),
            dropout=config["model"]["dropout"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)

    elif model_type == "Mamba_perchannel":
        # The proposed model on a subset of the channels.
        model = PerChannelMamba_model(
            input_dim=config["model"]["input_size"],
            d_per_ch=config["model"]["d_per_ch"],
            n_layers=config["model"]["n_layers"],
            d_state=config["model"]["d_state"],
            d_conv=config["model"]["d_conv"],
            expand=config["model"]["expand"],
            headdim=config["model"].get("headdim", 64),
            chunk_size=config["model"].get("chunk_size", 256),
            dropout=config["model"]["dropout"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
            use_pooling=config["model"]["use_pooling"],
        ).to(device)

    elif model_type == "MLP":
        # Simple baselines.
        model = MLP_model(
            input_dim=config["model"]["input_size"],
            seq_len=config["model"]["seq_len"],
            hidden=tuple(config["model"]["hidden"]),
            dropout=config["model"]["dropout"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
        ).to(device)

    elif model_type == "CNN1d":
        model = CNN1d_model(
            input_dim=config["model"]["input_size"],
            channels=config["model"]["channels_conv"],
            kernel=config["model"]["kernel"],
            dilations=tuple(config["model"]["dilations"]),
            dropout=config["model"]["dropout"],
            reg_layers=config["model"]["reg_layers"],
            reg_neurons=config["model"]["reg_neurons"],
        ).to(device)

    else:
        raise ValueError(f"Model type '{model_type}' not supported")

    # A model trained on a subset of the inputs picks
    # its channels from the full (B, T, 3) tensor (no-op without model.channels).
    model = wrap_channels(model, config["model"])

    loss_type = config["loss"]["type"]
    if loss_type == "MSELoss":
        loss_fn = nn.MSELoss(reduction="mean")
    elif loss_type == "HuberLoss":
        loss_fn = nn.HuberLoss(delta=config["loss"].get("delta", 1.0), reduction="mean")
    else:
        raise ValueError(f"Loss {loss_type} not supported")

    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)
    
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total parameters of the {model_type}: {total_params}")
        
    trainer = Trainer(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        config=config,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_model=True,
        use_amp=config["training"]["use_amp"],
        monitor=False,
    )

    trainer.run(config["model"]["name"])

    end_time = time.time() - start_time
    logging.info(f"Total time: {end_time:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="config/lstm_params.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (weight init, data shuffling, dropout).",
    )
    args = parser.parse_args()

    main(args)
