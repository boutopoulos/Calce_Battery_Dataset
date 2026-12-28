"""The path of the mixer adjacency during training, for both initialisations.

Trains the per-channel + mixer model from its start with the shared recipe (AdamW 1e-3, wd 1e-3, Huber, batch 32,
accumulation 4, clip 1) for 30 epochs on one split, and log the adjacency after
every optimiser step. Net displacement against path length tells whether the
adjacency follows a consistent direction.

  python scripts/mixer_training_trace.py
"""
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.Mamba_graph import MambaGraph_model  # noqa: E402
from src.utils.trainer import Datahandler, set_seed  # noqa: E402

dev = torch.device("cuda")
SPLIT = "batch_35_36__val_37__test_38"

for config_file, label in [("config/mamba_graph_params.yaml", "standard init (1 x identity)"),
                           ("config/mamba_graph_sharp_params.yaml", "sharp init (5 x identity)")]:
    cfg = yaml.safe_load(open(ROOT / config_file))
    cfg["split_method"]["approach"] = SPLIT
    c = cfg["model"]
    set_seed(42)
    data = Datahandler(cfg)
    model = MambaGraph_model(
        input_dim=c["input_size"], d_model=c["d_model"], n_layers=c["n_layers"],
        d_state=c["d_state"], d_conv=c["d_conv"], expand=c["expand"], dropout=c["dropout"],
        attn_type=c["attn_type"], reg_layers=c["reg_layers"], reg_neurons=c["reg_neurons"],
        use_pooling=c["use_pooling"], use_graph=c.get("use_graph", True),
        channel_mode=c.get("channel_mode", "independent"),
        adj_init_scale=c.get("adj_init_scale", 1.0)).to(dev).train()

    adj = [b.graph_mixer.adj for b in model.blocks]
    linear = [b.graph_mixer.feature_transform.weight for b in model.blocks]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    assert all(any(p is q for g in opt.param_groups for q in g["params"]) for p in adj)

    X = torch.tensor(data.X_train, dtype=torch.float32, device=dev)
    y = torch.tensor(data.y_train, dtype=torch.float32, device=dev).view(-1)
    A_start = [a.detach().clone() for a in adj]
    W_start = [w.detach().clone() for w in linear]
    previous = [a.detach().clone() for a in adj]
    path = [0.0] * len(adj)
    steps = 0
    generator = torch.Generator(device="cpu").manual_seed(0)
    for epoch in range(30):
        order = torch.randperm(len(X), generator=generator)
        for k, i in enumerate(range(0, len(X), 32)):
            idx = order[i:i + 32].to(dev)
            (torch.nn.functional.huber_loss(model(X[idx]), y[idx]) / 4).backward()
            if (k + 1) % 4 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                steps += 1
                for l, a in enumerate(adj):
                    path[l] += (a.detach() - previous[l]).norm().item()
                    previous[l] = a.detach().clone()

    print(f"\n=== {label}: {steps} optimiser steps on {SPLIT}")
    for l in range(len(adj)):
        displacement = (adj[l].detach() - A_start[l]).norm().item()
        linear_change = ((linear[l].detach() - W_start[l]).norm() / W_start[l].norm()).item()
        diag = torch.softmax(adj[l].detach(), -1).diag().cpu().numpy().round(3).tolist()
        print(f"  layer {l}: ||A - A_start|| = {displacement:.4f}   path = {path[l]:.4f}   "
              f"ratio = {displacement / path[l]:.3f}   softmax diag = {diag}   "
              f"mixer linear rel. change = {linear_change:.2f}")
