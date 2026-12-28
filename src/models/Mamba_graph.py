import torch
import torch.nn as nn
from mamba_ssm import Mamba2
from typing import Optional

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
# 2. PHYSICAL-CHANNEL GRAPH MIXER (3-node, V/I/R as nodes)
# ====================================================================== #
class PhysicalChannelGraph(nn.Module):
    """Learned 3x3 adjacency over the V/I/R physical channels.

    At every timestep, each channel's d_per_ch features get aggregated via
    an adjacency-weighted sum over the three nodes (V, I, R). The 3x3
    adjacency is the interpretable artifact: rows sum to one (softmax) and
    encode "how much each source channel contributes to each target
    channel's updated representation."
    """

    def __init__(self, d_per_ch: int, dropout: float = 0.0, init_scale: float = 1.0):
        super().__init__()
        # 3x3 adjacency logits, initialized as init_scale * identity + small
        # noise. With the default scale 1 the row softmax starts at about
        # 0.58 / 0.21 / 0.21, i.e. each stream receives about a fifth of each
        # of the other two; scale 5 starts it at about
        # 0.99 on the diagonal, i.e. close to no mixing.
        adj_init = init_scale * torch.eye(3) + 0.01 * torch.randn(3, 3)
        self.adj = nn.Parameter(adj_init)

        # Per-node linear transform applied after aggregation. Shared across
        # the three nodes — keeps params small and the interpretability story
        # focused on the adjacency.
        self.feature_transform = nn.Linear(d_per_ch, d_per_ch)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, 3, d_per_ch)
        adj_norm = torch.softmax(self.adj, dim=-1)  # rows sum to 1

        # Adjacency-weighted aggregation over the 3 channel nodes per timestep.
        # einsum: for each (b, t, target i, feature d):
        #   h_agg[b, t, i, d] = sum_j adj_norm[i, j] * h[b, t, j, d]
        h_agg = torch.einsum('ij,btjd->btid', adj_norm, h)

        h_out = self.feature_transform(h_agg)
        h_out = self.activation(h_out)
        h_out = self.dropout(h_out)
        return h_out


# ====================================================================== #
# 3. PHYSICAL-GRAPH MAMBA BLOCK
#    Per-channel temporal mixing (one Mamba per V/I/R) + cross-channel
#    graph mixing. Physical identity of V, I, R is preserved end-to-end.
# ====================================================================== #
class PhysicalGraphMambaBlock(nn.Module):
    def __init__(
        self,
        d_per_ch: int,
        d_state: int,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
        use_graph: bool = True,
        adj_init_scale: float = 1.0,
        headdim: int = 64,
        chunk_size: int = 256,
    ):
        super().__init__()
        self.use_graph = use_graph

        # 1. Per-channel temporal mixing: three independent Mamba2 stacks,
        #    one per V/I/R, each with its own LayerNorm.
        self.norm_temporal = nn.ModuleList([
            nn.LayerNorm(d_per_ch) for _ in range(3)
        ])
        self.temporal_mixers = nn.ModuleList([
            Mamba2(
                d_model=d_per_ch,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                headdim=headdim,
                chunk_size=chunk_size,
            ) for _ in range(3)
        ])
        self.dropout_temp = nn.Dropout(dropout)

        # 2. Cross-channel mixing via 3-node graph. Optional: with
        #    use_graph=False the three V/I/R streams never exchange
        #    information, which isolates the per-channel split from the graph
        #    mixer -- the two mechanisms this model bundles together.
        if use_graph:
            self.norm_spatial = nn.LayerNorm(d_per_ch)
            self.graph_mixer = PhysicalChannelGraph(
                d_per_ch, dropout=dropout, init_scale=adj_init_scale)
        else:
            self.norm_spatial = None
            self.graph_mixer = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, 3, d_per_ch)

        # Temporal mixing per channel (pre-norm residual).
        residual = h
        h_normed = torch.stack(
            [self.norm_temporal[c](h[:, :, c, :]) for c in range(3)], dim=2
        )
        h_temporal = torch.stack(
            [self.temporal_mixers[c](h_normed[:, :, c, :]) for c in range(3)],
            dim=2,
        )
        h_temporal = self.dropout_temp(h_temporal)
        h = residual + h_temporal

        # Cross-channel graph mixing (pre-norm residual).
        if self.use_graph:
            residual = h
            h_normed = self.norm_spatial(h)  # LayerNorm over last dim
            h_spatial = self.graph_mixer(h_normed)
            h = residual + h_spatial

        return h


# ====================================================================== #
# 3b. JOINT-STREAM BLOCK (controlled comparison)
#     Same pre-norm residual Mamba2 block as one per-channel stream above,
#     but over a single stream that carries all three channels together.
# ====================================================================== #
class JointMambaBlock(nn.Module):
    def __init__(self, d_model, d_state, d_conv=4, expand=2, dropout=0.0,
                 headdim=64, chunk_size=256):
        super().__init__()
        self.norm_temporal = nn.LayerNorm(d_model)
        self.temporal_mixer = Mamba2(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
            headdim=headdim, chunk_size=chunk_size,
        )
        self.dropout_temp = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, d_model)
        return h + self.dropout_temp(self.temporal_mixer(self.norm_temporal(h)))


# ====================================================================== #
# 4. FULL MODEL
# ====================================================================== #
class MambaGraph_model(nn.Module):
    """Mamba over physical V/I/R channels with a learned 3x3 cross-channel
    graph.

    Each of V, I, R has its own embedding stream and its own per-layer
    Mamba2 (temporal mixer). A 3-node graph layer mixes across the three
    streams at every block, using a learned 3x3 adjacency. The physical
    identity of each channel is preserved end-to-end, so the per-layer
    adjacency matrices are directly interpretable ("how strongly does
    internal resistance contribute to voltage's representation at this layer").

    Param-matched to the latent-channel Graph Mamba via d_per_ch = d_model // 3.
    """

    def __init__(
        self,
        input_dim: int,       # must be 3 (V, I, R)
        d_model: int,         # split into d_per_ch = d_model // 3 per channel
        n_layers: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        attn_type: Optional[str] = None,
        reg_layers: int = 2,
        reg_neurons: int = 64,
        use_pooling: bool = False,
        use_graph: bool = True,
        channel_mode: str = "independent",
        adj_init_scale: float = 1.0,
        headdim: int = 64,
        chunk_size: int = 256,
    ):
        super().__init__()
        if channel_mode not in ("independent", "joint"):
            raise ValueError(f"channel_mode must be 'independent' or 'joint'; got {channel_mode}")
        if channel_mode == "joint" and use_graph:
            raise ValueError("channel_mode='joint' has a single stream: set use_graph=False")
        self.channel_mode = channel_mode
        if input_dim != 3:
            raise ValueError(
                f"MambaGraph_model expects input_dim=3 (V, I, R); got {input_dim}"
            )

        self.use_pooling = use_pooling
        self.use_graph = use_graph
        self.dropout = nn.Dropout(dropout)

        if channel_mode == "joint":
            # Controlled ablation: one stream of width d_model sees V, I and R
            # together from the embedding on. Everything else (block, state
            # size, init, dropout, pooling, regression head) is unchanged, so
            # the only difference from the per-channel model is channel mixing.
            self.d_per_ch = d_model
            self.fused_dim = d_model
            self.embed = nn.ModuleList([nn.Linear(3, d_model)])
            self.blocks = nn.ModuleList([
                JointMambaBlock(d_model, d_state, d_conv, expand, dropout, headdim, chunk_size)
                for _ in range(n_layers)
            ])
            self.final_norm = nn.LayerNorm(d_model)
        else:
            self.d_per_ch = d_model // 3  # may lose 1-2 latent units if d_model %3 != 0
            self.fused_dim = 3 * self.d_per_ch

            # Per-channel embedding: Linear(1 -> d_per_ch), one per V/I/R.
            self.embed = nn.ModuleList([
                nn.Linear(1, self.d_per_ch) for _ in range(3)
            ])

            # Stack of physical-graph Mamba blocks.
            self.blocks = nn.ModuleList([
                PhysicalGraphMambaBlock(
                    d_per_ch=self.d_per_ch,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dropout=dropout,
                    use_graph=use_graph,
                    adj_init_scale=adj_init_scale,
                    headdim=headdim,
                    chunk_size=chunk_size,
                ) for _ in range(n_layers)
            ])

            # Final per-channel LayerNorm (applied over last dim = d_per_ch).
            self.final_norm = nn.LayerNorm(self.d_per_ch)

        # Pooling head operates on the flattened 3-channel representation.
        if attn_type is not None and str(attn_type).lower() != "none":
            self.attention = get_gating_attention(attn_type, self.fused_dim)
        else:
            self.attention = None

        self.regressor = ParametricRegressor(
            hidden_dim=self.fused_dim,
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
        # Init only components owned here. Mamba2 keeps its own init; the
        # PhysicalChannelGraph initializes its own adjacency (eye + noise);
        # the regressor self-inits in its __init__.
        for embed in self.embed:
            embed.apply(self.init_weights)
        if self.attention is not None:
            self.attention.apply(self.init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 3) with channels (V, I, R) in this order.

        if self.channel_mode == "joint":
            # One stream over all three channels: (B, T, 3) -> (B, T, d_model).
            h = self.dropout(self.embed[0](x))
            for block in self.blocks:
                h = block(h)
            h_flat = self.final_norm(h)
        else:
            # Embed each physical channel independently: (B, T, 1) -> (B, T, d_per_ch).
            h_channels = [self.embed[c](x[:, :, c:c + 1]) for c in range(3)]

            # Stack into per-channel tensor: (B, T, 3, d_per_ch).
            h = torch.stack(h_channels, dim=2)
            h = self.dropout(h)

            for block in self.blocks:
                h = block(h)

            h = self.final_norm(h)

            # Flatten channel dim for the pooling/regression head:
            # (B, T, 3, d_per_ch) -> (B, T, 3 * d_per_ch).
            B, T = h.shape[0], h.shape[1]
            h_flat = h.reshape(B, T, self.fused_dim)

        if self.attention is not None:
            h_flat = self.dropout(h_flat)
            h_gated, _ = self.attention(h_flat)
            features = h_gated.sum(dim=1)  # softmax-weighted average
        elif self.use_pooling:
            features = h_flat.mean(dim=1)  # global average pooling
        else:
            # Last timestep — Mamba is causal so this is well-defined.
            features = h_flat[:, -1]

        return self.regressor(features).squeeze(-1)

    # ------- Interpretability helpers (for plots in the paper) ------- #
    def get_adjacencies(self):
        """Raw 3x3 adjacency parameter per layer (pre-softmax).

        Empty when the model was built with use_graph=False -- there is no
        mixer to report.
        """
        if not self.use_graph:
            return []
        return [block.graph_mixer.adj.detach().cpu().numpy()
                for block in self.blocks]

    def get_normalized_adjacencies(self):
        """Softmax-row-normalized 3x3 adjacencies per layer — the directly
        interpretable matrices to plot. Empty when use_graph=False."""
        if not self.use_graph:
            return []
        return [
            torch.softmax(block.graph_mixer.adj, dim=-1).detach().cpu().numpy()
            for block in self.blocks
        ]
