import torch.nn as nn
from mamba_ssm import Mamba2
from .attention_gating import get_gating_attention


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
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x):
        for i in range(len(self.layers)):
            x = self.layers[i](x)
            x = self.activation(x)
            x = self.norms[i](x)
            x = self.dropouts[i](x)
        return self.final_layer(x)


# ======================================================================#
class MambaAttentionBlock(nn.Module):
    """Mamba sub-residual + optional attention sub-residual (Jamba-style)."""

    def __init__(self, d_model, d_state, d_conv, expand, dropout, attn_type,
                 headdim=64, chunk_size=256):
        super().__init__()

        self.norm_mamba = nn.LayerNorm(d_model)
        self.mamba = Mamba2(
            d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            chunk_size=chunk_size,
        )

        if attn_type is not None:
            self.norm_attn = nn.LayerNorm(d_model)
            self.attention = get_gating_attention(attn_type, d_model)
        else:
            self.norm_attn = None
            self.attention = None

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        residual = x
        x = self.norm_mamba(x)
        x = self.mamba(x)
        x = self.dropout(x)
        x = x + residual

        if self.norm_attn is not None and self.attention is not None:
            residual = x
            x = self.norm_attn(x)
            x, _ = self.attention(x)
            x = self.dropout(x)
            x = residual + x
        return x


# ======================================================================#
class MambaAttention_model(nn.Module):
    def __init__(
        self,
        input_dim,
        d_model,
        n_layers,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
        attn_type=None,
        reg_layers=2,
        reg_neurons=64,
        use_pooling=False,
        headdim=64,
        chunk_size=256,
    ):
        super().__init__()

        self.use_pooling = use_pooling
        self.input_proj = nn.Linear(input_dim, d_model)
        self.dropout = nn.Dropout(p=dropout)

        self.blocks = nn.ModuleList([
            MambaAttentionBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                attn_type=attn_type,
                headdim=headdim,
                chunk_size=chunk_size,
            ) for _ in range(n_layers)
        ])

        self.norm_f = nn.LayerNorm(d_model)

        if attn_type is not None:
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

    def init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=0.01, mode='fan_in')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def apply_custom_init(self):
        # Touch only the components owned by this wrapper. Mamba2 keeps its
        # own init; the regressor self-inits in its __init__.
        self.input_proj.apply(self.init_weights)
        self.norm_f.apply(self.init_weights)

        for block in self.blocks:
            block.norm_mamba.apply(self.init_weights)
            if block.attention is not None:
                block.norm_attn.apply(self.init_weights)
                block.attention.apply(self.init_weights)

        if self.attention is not None:
            self.attention.apply(self.init_weights)

    def forward(self, x):
        x = self.input_proj(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm_f(x)

        if self.attention is not None:
            # Parity with Mamba.py / LSTM head: dropout before the pool.
            x = self.dropout(x)
            x_gated, _ = self.attention(x)
            features = x_gated.sum(dim=1)  # softmax-weighted average
        elif self.use_pooling:
            features = x.mean(dim=1)  # global average pooling
        else:
            # Last timestep — Mamba is causal so this is well-defined.
            features = x[:, -1]

        return self.regressor(features).squeeze(-1)
