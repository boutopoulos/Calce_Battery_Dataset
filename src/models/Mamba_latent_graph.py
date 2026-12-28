import torch
import torch.nn as nn
from mamba_ssm import Mamba2
from typing import Optional
from torch_geometric.nn import DenseGCNConv

from .attention_gating import get_gating_attention

# ====================================================================== #
# 1. PARAMETRIC REGRESSOR
# ====================================================================== #
class ParametricRegressor(nn.Module):
    def __init__(self, hidden_dim, n_layers, n_neurons, out_dim, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.activation = nn.GELU()

        input_d = hidden_dim
        current_d = n_neurons

        for _ in range(n_layers):
            self.layers.append(nn.Linear(input_d, current_d))
            self.norms.append(nn.LayerNorm(current_d))
            self.dropouts.append(nn.Dropout(dropout))

            input_d = current_d
            current_d = max(8, current_d // 2)

        self.final_layer = nn.Linear(input_d, out_dim)
        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        for i in range(len(self.layers)):
            x = self.layers[i](x)
            x = self.activation(x)
            x = self.norms[i](x)
            x = self.dropouts[i](x)
        return self.final_layer(x)

# ====================================================================== #
# 2. LEARNED GRAPH MIXER (SPATIAL / CHANNEL MIXING)
#    Graph is over the d_model LATENT channels — the baseline contrast to
#    Mamba_graph.py, which puts the graph on the 3 physical V/I/T channels.
# ====================================================================== #
class PyG_LearnedGraphMixer(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        # d_model nodes (latent channels). Adjacency initialized as identity
        # plus a small noise term.
        adj_init = torch.eye(d_model) + torch.randn(d_model, d_model) * 0.01
        self.adj_matrix = nn.Parameter(adj_init)

        # PyG DenseGCNConv. Each node has 1 feature (a scalar) per timestep.
        self.gcn = DenseGCNConv(in_channels=1, out_channels=1)

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T, d_model). Reshape so each (b, t) is an independent
        # d_model-node graph with one scalar feature per node.
        B, L, D = x.shape
        x_reshaped = x.view(B * L, D, 1)

        # Softmax-normalize adjacency rows for stable message-passing weights.
        adj_normalized = torch.softmax(self.adj_matrix, dim=-1)

        # Apply the GCN. adj_normalized broadcasts across the (B*L) graphs.
        x_out = self.gcn(x_reshaped, adj_normalized)

        x_out = x_out.view(B, L, D)
        x_out = self.activation(x_out)
        x_out = self.dropout(x_out)
        return x_out

# ====================================================================== #
# 3. SPATIO-TEMPORAL GRAPH BLOCK
# ====================================================================== #
class GraphMambaBlock(nn.Module):
    """Temporal Mixing (Mamba) + Spatial/Channel Mixing (Graph over latent dims)."""

    def __init__(self, d_model: int, d_state: int, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.0,
                 headdim: int = 64, chunk_size: int = 256):
        super().__init__()

        # Temporal part
        self.norm1 = nn.LayerNorm(d_model)
        self.temporal_mixer = Mamba2(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
            headdim=headdim, chunk_size=chunk_size,
        )
        self.dropout_temp = nn.Dropout(dropout)

        # Channel part (latent-channel graph)
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mixer = PyG_LearnedGraphMixer(d_model=d_model, dropout=dropout)

    def forward(self, x):
        # Temporal mixing
        residual = x
        x_normed = self.norm1(x)
        x_temporal = self.temporal_mixer(x_normed)
        x_temporal = self.dropout_temp(x_temporal)
        x = residual + x_temporal

        # Channel mixing (graph message passing over latent channels)
        residual = x
        x_normed = self.norm2(x)
        x_channel = self.channel_mixer(x_normed)
        x = residual + x_channel

        return x

# ====================================================================== #
# 4. FULL MODEL: LATENT-CHANNEL GRAPH MAMBA
#    Single branch (no dual-state). The graph mixes the d_model latent
#    channels at every block. This is the baseline against Mamba_graph.py
#    (physical V/I/T channels): same temporal backbone, graph topology is
#    the only thing that differs.
# ====================================================================== #
class MambaLatentGraph_model(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_layers: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        attn_type: Optional[str] = None,
        reg_layers: int = 2,
        reg_neurons: int = 64,
        use_pooling: bool = False,
        headdim: int = 64,
        chunk_size: int = 256,
    ):
        super().__init__()
        self.use_pooling = use_pooling
        self.dropout = nn.Dropout(dropout)

        self.input_proj = nn.Linear(input_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

        # Single branch of GraphMambaBlocks.
        self.blocks = nn.ModuleList([
            GraphMambaBlock(d_model, d_state, d_conv, expand, dropout, headdim, chunk_size)
            for _ in range(num_layers)
        ])

        self.norm_f = nn.LayerNorm(d_model)

        # Pooling head sized to d_model (no longer doubled).
        if attn_type is not None and str(attn_type).lower() != "none":
            self.attention = get_gating_attention(attn_type, d_model)
        else:
            self.attention = None

        self.regressor = ParametricRegressor(
            hidden_dim=d_model,
            n_layers=reg_layers,
            n_neurons=reg_neurons,
            out_dim=1,
            dropout=dropout,
        )

        self.apply_custom_init()

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def apply_custom_init(self):
        # Only re-init components whose target differs from PyTorch defaults.
        # PyG_LearnedGraphMixer initializes its own adjacency (eye + small
        # noise) and DenseGCNConv uses PyG's defaults. Mamba2 keeps its own;
        # the regressor self-inits.
        self.input_proj.apply(self.init_weights)
        if self.attention is not None:
            self.attention.apply(self.init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = self.input_proj(x)
        x_proj = self.layer_norm(x_proj)
        x_proj = self.dropout(x_proj)

        h = x_proj
        for block in self.blocks:
            h = block(h)
        h = self.norm_f(h)

        if self.attention is not None:
            h = self.dropout(h)
            h_gated, _ = self.attention(h)
            features = h_gated.sum(dim=1)  # softmax-weighted average
        elif self.use_pooling:
            features = h.mean(dim=1)  # global average pooling
        else:
            # Last timestep — Mamba is causal so this is well-defined.
            features = h[:, -1]

        return self.regressor(features).squeeze(-1)
