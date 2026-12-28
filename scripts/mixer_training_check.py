"""How far the mixer adjacency moves from its start, for both initialisations.

From the checkpoints of the per-channel model with the mixer:
  * how far the trained adjacency logits are from the exact starting values
    (the start is rebuilt as train.py builds it: set_seed -> Datahandler -> model);
  * the gradient norm of the adjacency at the trained weights and at the start,
    against that of the mixer's shared linear layer (one fixed batch of 256
    training samples, Huber loss).

  python scripts/mixer_training_check.py
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.Mamba_graph import MambaGraph_model  # noqa: E402
from src.utils.paths import OUTPUTS  # noqa: E402
from src.utils.trainer import Datahandler, set_seed  # noqa: E402

dev = torch.device("cuda")

VARIANTS = [
    # (folder prefix, config used for training, label)
    ("manual_", "config/mamba_graph_params.yaml", "mixer, standard init (1 x identity)"),
    ("manual_sharp_", "config/mamba_graph_sharp_params.yaml", "mixer, sharp init (5 x identity)"),
]


def build_as_train_py(c):
    # the same constructor call as scripts/train.py, including adj_init_scale
    return MambaGraph_model(
        input_dim=c["input_size"], d_model=c["d_model"], n_layers=c["n_layers"],
        d_state=c["d_state"], d_conv=c["d_conv"], expand=c["expand"], dropout=c["dropout"],
        attn_type=c["attn_type"], reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"],
        use_pooling=c["use_pooling"], use_graph=c.get("use_graph", True),
        channel_mode=c.get("channel_mode", "independent"),
        adj_init_scale=c.get("adj_init_scale", 1.0))


for prefix, config_file, label in VARIANTS:
    base_cfg = yaml.safe_load(open(ROOT / config_file))
    checkpoints = sorted(glob.glob(str(OUTPUTS / f"trained_models/{prefix}batch_*/seed_*/Mamba_graph_best.pt")))
    moved, start_noise, softmax_diag = [], [], []
    grad_adj_trained, grad_linear_trained, grad_adj_start = [], [], []
    for ckpt in checkpoints:
        ckpt = Path(ckpt)
        seed = int(ckpt.parent.name.split("_")[1])
        split = ckpt.parent.parent.name.replace(prefix, "")
        snapshot = json.loads((ckpt.parent / "Mamba_graph_best.json").read_text())

        # the starting point, rebuilt in the order of train.py
        cfg = json.loads(json.dumps(base_cfg))
        cfg["split_method"]["approach"] = split
        cfg["training"]["seed"] = seed
        set_seed(seed)
        data = Datahandler(cfg)
        data.get_dataloaders(dev)
        start_model = build_as_train_py(snapshot)
        scale = snapshot.get("adj_init_scale", 1.0)
        A_start = torch.stack([b.graph_mixer.adj.detach().clone() for b in start_model.blocks])

        weights = {k.removeprefix("_orig_mod."): v for k, v in torch.load(ckpt, map_location="cpu").items()}
        A_trained = torch.stack([weights[f"blocks.{l}.graph_mixer.adj"] for l in range(len(start_model.blocks))])

        moved.append((A_trained - A_start).abs().max().item())
        start_noise.append((A_start - scale * torch.eye(3)).abs().max().item())
        softmax_diag.append(torch.softmax(A_trained, -1).diagonal(dim1=-2, dim2=-1).mean().item())

        X = torch.tensor(data.X_train[:256], dtype=torch.float32, device=dev)
        y = torch.tensor(data.y_train[:256], dtype=torch.float32, device=dev).view(-1)
        for tag in ("trained", "start"):
            if tag == "trained":
                model = build_as_train_py(snapshot)
                model.load_state_dict(weights)
            else:
                model = start_model
            model = model.to(dev).eval()
            model.zero_grad()
            torch.nn.functional.huber_loss(model(X), y).backward()
            g_adj = st.mean(b.graph_mixer.adj.grad.norm().item() for b in model.blocks)
            if tag == "trained":
                grad_adj_trained.append(g_adj)
                grad_linear_trained.append(st.mean(b.graph_mixer.feature_transform.weight.grad.norm().item()
                                                   for b in model.blocks))
            else:
                grad_adj_start.append(g_adj)

    print(f"\n=== {label}: {len(checkpoints)} checkpoints x 4 layers")
    print(f"  noise of the start around {scale:g} x I : median {st.median(start_noise):.4f}")
    print(f"  max |A_trained - A_start| (logits)   : median {st.median(moved):.2e}, max {max(moved):.2e}")
    print(f"  softmax diagonal of A_trained         : median {st.median(softmax_diag):.4f}")
    print(f"  ||grad A|| at the start   : median {st.median(grad_adj_start):.2e}")
    print(f"  ||grad A|| trained        : median {st.median(grad_adj_trained):.2e}")
    print(f"  ||grad W (mixer linear)|| : median {st.median(grad_linear_trained):.2e}")
