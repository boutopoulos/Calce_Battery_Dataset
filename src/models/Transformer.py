import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.0, max_len=371):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ======================================================#
class ParametricRegressor(nn.Module):
    def __init__(self, hidden_dim, n_layers, n_neurons, out_dim, dropout):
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
            self.dropouts.append(nn.Dropout(p=dropout))

            input_d = current_d
            current_d = max(16, current_d // 2)

        self.final_layer = nn.Linear(input_d, out_dim)

        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight)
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


# ======================================================#


class Transformer_model(nn.Module):
    """Sequence regressor with three pooling options:
    - 'mean': mean over all timesteps (default; principled for a
       non-causal encoder).
    - 'cls':  prepend a learnable [CLS] token and read its final hidden state.
    - 'last': last timestep (kept for parity ablation with LSTM/GRU).
    """

    def __init__(
        self,
        input_dim,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        dropout,
        reg_layers,
        reg_neurons,
        pool="mean",
        max_len=371,
    ):
        super().__init__()

        if pool not in ("mean", "cls", "last"):
            raise ValueError(
                f"pool must be 'mean', 'cls', or 'last'; got {pool!r}"
            )
        self.pool = pool

        self.input_proj = nn.Linear(input_dim, d_model)

        # CLS adds one extra position to the encoded sequence.
        pe_max_len = max_len + 1 if pool == "cls" else max_len
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=pe_max_len)

        if pool == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            self.cls_token = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,  # pre-norm
        )

        final_encoder_norm = nn.LayerNorm(d_model)

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=final_encoder_norm,
        )

        self.regressor = ParametricRegressor(
            d_model, reg_layers, reg_neurons, out_dim=1, dropout=dropout
        )

        # Init transformer-specific components only; regressor self-inits.
        self.input_proj.apply(self.init_weights)
        self.transformer_encoder.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.input_proj(x)
        B = x.size(0)

        if self.cls_token is not None:
            # Prepend CLS token (fixed-length sequences → no padding mask needed).
            cls = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls, x], dim=1)

        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)

        if self.pool == "cls":
            features = x[:, 0]
        elif self.pool == "mean":
            features = x.mean(dim=1)  # global average pooling
        else:  # 'last'
            features = x[:, -1]  # last timestep

        return self.regressor(features).squeeze(-1)


class WarmUpCosineSchedule(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps, T_max, eta_min=0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            return [
                base_lr * (self.last_epoch + 1) / self.warmup_steps
                for base_lr in self.base_lrs
            ]
        else:
            return [
                self.eta_min
                + (base_lr - self.eta_min)
                * (
                    1
                    + math.cos(
                        math.pi
                        * (self.last_epoch - self.warmup_steps)
                        / (self.T_max - self.warmup_steps)
                    )
                )
                / 2
                for base_lr in self.base_lrs
            ]
