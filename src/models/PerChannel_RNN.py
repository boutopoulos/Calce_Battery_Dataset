"""Per-channel recurrent baselines.

The per-channel Mamba keeps voltage, current and resistance in separate
streams and joins them only at the readout. To tell whether its behaviour
comes from the Mamba-2 backbone or from that structure, the same structure is
built here around the recurrent baselines: one bidirectional GRU or LSTM stack
per channel, the streams concatenated only before the shared mean-pooling
readout and regression head.

Each stream is the body of GRU_model / LSTM_model unchanged (input projection,
stacked bidirectional layers with LayerNorm after each, dropout between layers,
no residual), taken from an instance of that class so that its layers and
their initialisation are exactly those of the joint-stream baseline. Only the
input width (1 instead of 3) and the hidden size, which is reduced to keep the
total parameter count at the ~500K budget, differ.
"""
import torch
import torch.nn as nn

from .GRU import GRU_model, ParametricRegressor as GRURegressor
from .LSTM import LSTM_model, ParametricRegressor as LSTMRegressor


class RecurrentStream(nn.Module):
    """One channel's recurrent stack, without a readout: (B, T, 1) -> (B, T, out)."""

    def __init__(self, cell, hidden_dim, num_layers, dropout, bidirectional):
        super().__init__()
        if cell == "GRU":
            core_cls, layers_attr = GRU_model, "gru_layers"
        elif cell == "LSTM":
            core_cls, layers_attr = LSTM_model, "lstm_layers"
        else:
            raise ValueError(f"cell must be 'GRU' or 'LSTM'; got {cell}")
        # Build the joint-stream model for a single input channel and keep its
        # body; its regression head is discarded (the streams share one head).
        core = core_cls(
            input_dim=1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            reg_layers=1,
            reg_neurons=16,
            bidirectional=bidirectional,
            attn_type=None,
            skip_connections=False,
            use_pooling=True,
        )
        self.input_proj = core.input_proj
        self.rnn_layers = getattr(core, layers_attr)
        self.norm_layers = core.norm_layers
        self.dropout = core.dropout
        self.out_dim = hidden_dim * 2 if bidirectional else hidden_dim

    def forward(self, x):
        h = self.input_proj(x)
        n = len(self.rnn_layers)
        for i in range(n):
            h, _ = self.rnn_layers[i](h)
            h = self.norm_layers[i](h)
            if i < n - 1:
                h = self.dropout(h)
        return h


class PerChannelRNN_model(nn.Module):
    """Per-channel GRU or LSTM: one recurrent stream per input channel,
    concatenated before the mean-pooling readout and the regression head of
    the joint-stream baseline."""

    def __init__(
        self,
        cell,
        input_dim,
        hidden_dim,
        num_layers,
        dropout,
        reg_layers,
        reg_neurons,
        bidirectional=True,
        use_pooling=True,
    ):
        super().__init__()
        if not use_pooling:
            raise ValueError("PerChannelRNN_model supports only the mean-pooling readout")
        self.cell = cell
        self.streams = nn.ModuleList([
            RecurrentStream(cell, hidden_dim, num_layers, dropout, bidirectional)
            for _ in range(input_dim)
        ])
        self.fused_dim = input_dim * self.streams[0].out_dim
        regressor_cls = GRURegressor if cell == "GRU" else LSTMRegressor
        self.regressor = regressor_cls(
            self.fused_dim, reg_layers, reg_neurons, 1, dropout=dropout
        )

    def forward(self, x):
        # x: (B, T, C); channel c goes only through stream c.
        h = torch.cat(
            [stream(x[:, :, c:c + 1]) for c, stream in enumerate(self.streams)],
            dim=-1,
        )
        features = h.mean(dim=1)
        return self.regressor(features).squeeze(-1)
