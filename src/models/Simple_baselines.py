"""Simple neural baselines.

Both take the same (B, 128, 3) input as every other model, are trained with the
shared recipe and sit near the ~500K parameter budget of the main comparison.

- MLP_model: the flattened 128 x 3 input through fully connected layers, then
  the regression head shared by the recurrent baselines. There is no time axis
  to pool over.
- CNN1d_model: a stack of residual dilated 1D convolutions over the cycle
  (dilations 1, 2, 4, 8; non-causal, so every step sees both sides), then the
  mean-pooling readout and the same regression head.
"""
import torch
import torch.nn as nn

from .GRU import ParametricRegressor


def _init_linear(m):
    if isinstance(m, (nn.Linear, nn.Conv1d)):
        nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class MLP_model(nn.Module):
    def __init__(self, input_dim=3, seq_len=128, hidden=(640, 384), dropout=0.1,
                 reg_layers=2, reg_neurons=64):
        super().__init__()
        layers, d = [], input_dim * seq_len
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.LayerNorm(h), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.body.apply(_init_linear)
        self.regressor = ParametricRegressor(d, reg_layers, reg_neurons, 1, dropout=dropout)

    def forward(self, x):
        return self.regressor(self.body(x.flatten(1))).squeeze(-1)


class _ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, dilation, dropout, residual):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation,
                              padding=dilation * (kernel - 1) // 2)
        self.norm = nn.LayerNorm(c_out)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = residual

    def forward(self, h):
        # h: (B, C, T)
        y = self.dropout(self.act(self.norm(self.conv(h).transpose(1, 2)).transpose(1, 2)))
        return h + y if self.residual else y


class CNN1d_model(nn.Module):
    def __init__(self, input_dim=3, channels=176, kernel=5, dilations=(1, 2, 4, 8),
                 dropout=0.1, reg_layers=2, reg_neurons=64):
        super().__init__()
        blocks, c = [], input_dim
        for i, dil in enumerate(dilations):
            blocks.append(_ConvBlock(c, channels, kernel, dil, dropout, residual=i > 0))
            c = channels
        self.blocks = nn.Sequential(*blocks)
        self.blocks.apply(_init_linear)
        self.regressor = ParametricRegressor(channels, reg_layers, reg_neurons, 1, dropout=dropout)

    def forward(self, x):
        h = self.blocks(x.transpose(1, 2))       # (B, C, T)
        return self.regressor(h.mean(dim=2)).squeeze(-1)
