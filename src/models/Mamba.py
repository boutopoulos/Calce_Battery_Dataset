import torch.nn as nn
from mamba_ssm import Mamba2
from .attention_gating import get_gating_attention


class ParametricRegressor(nn.Module):
    def __init__(self, hidden_dim, n_layers, n_neurons, out_dim, dropout=0.1):
        super().__init__()

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        input_d = hidden_dim
        current_d = n_neurons

        self.activation = nn.GELU()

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
            nn.init.xavier_uniform_(m.weight)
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
    
#======================================================================#
class Mamba_model(nn.Module):
    def __init__(
        self,
        input_dim,
        d_model,
        n_layers,
        dropout,
        d_state,
        d_conv,
        expand,
        reg_layers,
        reg_neurons,
        attn_type=None,
        skip_connections=True,
        use_pooling=False,
        headdim=64,
        chunk_size=256,
    ):
        super().__init__()

        self.attn_type = attn_type
        self.skip_connections = skip_connections
        self.use_pooling = use_pooling

        self.input_proj = nn.Linear(input_dim, d_model)
        self.dropout = nn.Dropout(dropout)

        self.mamba_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()

        for _ in range(n_layers):
            self.mamba_layers.append(
                Mamba2(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    headdim=headdim,
                    chunk_size=chunk_size,
                )
            )
            self.norm_layers.append(nn.LayerNorm(d_model))

        self.final_norm = nn.LayerNorm(d_model)

        if attn_type is not None:
            self.attention = get_gating_attention(attn_type, d_model)
        else:
            self.attention = None

        self.regressor = ParametricRegressor(
            d_model, reg_layers, reg_neurons, out_dim=1, dropout=dropout
        )

        self.apply_custom_init()

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def apply_custom_init(self):
        # Touch only the components owned by this wrapper; Mamba2 has its own
        # carefully-designed init and the regressor self-inits in its __init__.
        self.input_proj.apply(self.init_weights)
        self.final_norm.apply(self.init_weights)
        for norm in self.norm_layers:
            norm.apply(self.init_weights)
        if self.attention is not None:
            self.attention.apply(self.init_weights)

    def forward(self, x):
        x = self.input_proj(x)

        for i in range(len(self.mamba_layers)):
            identity = x
            out = self.norm_layers[i](x)
            out = self.mamba_layers[i](out)
            out = self.dropout(out)
            x = identity + out if self.skip_connections else out

        x = self.final_norm(x)

        if self.attention is not None:
            # Parity with the LSTM/GRU head: dropout before the attention pool.
            x = self.dropout(x)
            x_gated, _ = self.attention(x)
            features = x_gated.sum(dim=1)  # softmax-weighted average
        elif self.use_pooling:
            features = x.mean(dim=1)  # global average pooling
        else:
            # Last timestep — Mamba is causal so this is well-defined.
            features = x[:, -1]

        return self.regressor(features).squeeze(-1)
        
