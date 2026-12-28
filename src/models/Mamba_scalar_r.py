"""Per-channel Mamba with any number of streams, and with some channels fed to
the head as scalars.

PerChannelMamba_model is the proposed model generalised to n input channels:
each channel listed as a stream gets its own embedding and its own stack of
pre-norm residual Mamba-2 blocks (PhysicalGraphMambaBlock with use_graph=False),
the streams share the final LayerNorm, and their mean-pooled outputs go to the
regression head. With the three channels V, I, R as streams it has the same
layers as the proposed model. Two uses:

- MambaScalarR_model: V and I as streams; the internal resistance, one
  value per cycle, joins the pooled stream features before the head as a
  single standardised scalar.
- PerChannelMamba_model on a subset of the inputs, wrapped by
  src/models/channel_select.ChannelSubset: V and I only, or V only.
"""
import torch
import torch.nn as nn
from mamba_ssm import Mamba2

from .Mamba_graph import ParametricRegressor


class StreamBlock(nn.Module):
    """The per-channel block of the proposed model without the graph mixer
    (PhysicalGraphMambaBlock with use_graph=False), for any number of streams."""

    def __init__(self, n_streams, d_per_ch, d_state, d_conv=4, expand=2, dropout=0.0,
                 headdim=64, chunk_size=256):
        super().__init__()
        self.n_streams = n_streams
        self.norm_temporal = nn.ModuleList([
            nn.LayerNorm(d_per_ch) for _ in range(n_streams)
        ])
        self.temporal_mixers = nn.ModuleList([
            Mamba2(d_model=d_per_ch, d_state=d_state, d_conv=d_conv, expand=expand,
                   headdim=headdim, chunk_size=chunk_size)
            for _ in range(n_streams)
        ])
        self.dropout_temp = nn.Dropout(dropout)

    def forward(self, h):
        # h: (B, T, n_streams, d_per_ch), pre-norm residual per stream.
        h_temporal = torch.stack(
            [self.temporal_mixers[c](self.norm_temporal[c](h[:, :, c, :]))
             for c in range(self.n_streams)],
            dim=2,
        )
        return h + self.dropout_temp(h_temporal)


class PerChannelMamba_model(nn.Module):
    """Per-channel Mamba-2 streams for the input channels not listed in
    `scalar_channels`; each scalar channel (constant within a cycle) is reduced
    to its mean over the steps and joined with the pooled streams before the head."""

    def __init__(
        self,
        input_dim=3,
        d_per_ch=64,
        n_layers=4,
        d_state=128,
        d_conv=4,
        expand=2,
        dropout=0.1,
        reg_layers=2,
        reg_neurons=64,
        use_pooling=True,
        scalar_channels=(),
        headdim=64,
        chunk_size=256,
    ):
        super().__init__()
        if not use_pooling:
            raise ValueError("PerChannelMamba_model supports only the mean-pooling readout")
        self.scalar_channels = tuple(int(c) for c in scalar_channels)
        self.seq_channels = tuple(c for c in range(input_dim) if c not in self.scalar_channels)
        if not self.seq_channels:
            raise ValueError("at least one channel must be a stream")
        n_seq = len(self.seq_channels)
        self.d_per_ch = d_per_ch
        self.fused_dim = n_seq * d_per_ch
        self.dropout = nn.Dropout(dropout)
        self.embed = nn.ModuleList([nn.Linear(1, d_per_ch) for _ in range(n_seq)])
        self.blocks = nn.ModuleList([
            StreamBlock(n_seq, d_per_ch, d_state, d_conv, expand, dropout, headdim, chunk_size)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_per_ch)
        self.regressor = ParametricRegressor(
            hidden_dim=self.fused_dim + len(self.scalar_channels),
            n_layers=reg_layers,
            n_neurons=reg_neurons,
            out_dim=1,
            dropout=dropout,
        )
        for embed in self.embed:
            nn.init.kaiming_normal_(embed.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(embed.bias)

    def forward(self, x):
        # x: (B, T, input_dim)
        h = torch.stack(
            [self.embed[i](x[:, :, c:c + 1]) for i, c in enumerate(self.seq_channels)],
            dim=2,
        )
        h = self.dropout(h)
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        B, T = h.shape[0], h.shape[1]
        features = h.reshape(B, T, self.fused_dim).mean(dim=1)
        if self.scalar_channels:
            # Constant within a cycle: the mean over the steps is the cycle's value.
            scalars = x[:, :, list(self.scalar_channels)].mean(dim=1)
            features = torch.cat([features, scalars], dim=-1)
        return self.regressor(features).squeeze(-1)


class MambaScalarR_model(PerChannelMamba_model):
    """Voltage and current in per-channel Mamba-2 streams; resistance
    (channel 2) as one scalar per cycle, joined with the pooled streams."""

    R_CHANNEL = 2

    def __init__(self, input_dim=3, **kwargs):
        if input_dim != 3:
            raise ValueError(f"MambaScalarR_model expects input_dim=3 (V, I, R); got {input_dim}")
        super().__init__(input_dim=3, scalar_channels=(self.R_CHANNEL,), **kwargs)
