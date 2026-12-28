import torch
import torch.nn as nn
from .attention import get_attention_layer


class ParametricRegressor(nn.Module):
    def __init__(self, hidden_dim, n_layers, n_neurons, out_dim, dropout):
        super().__init__()

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.activation = nn.GELU()

        input_d = hidden_dim
        current_dim = n_neurons

        for _ in range(n_layers):
            self.layers.append(nn.Linear(input_d, current_dim))
            self.norms.append(nn.LayerNorm(current_dim))
            self.dropouts.append(nn.Dropout(p=dropout))

            input_d = current_dim
            current_dim = max(16, current_dim // 2)

        self.final_layer = nn.Linear(input_d, out_dim)

        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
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


class GRU_model(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers,
        dropout,
        reg_layers,
        reg_neurons,
        bidirectional=True,
        attn_type=None,
        skip_connections=False,
        use_pooling=False,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.attn_type = attn_type
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(p=dropout)
        self.bidirectional = bidirectional
        self.skip_connections = skip_connections
        self.use_pooling = use_pooling

        gru_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.gru_output_dim = gru_output_dim

        self.gru_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()

        for i in range(num_layers):
            input_size = hidden_dim if i == 0 else gru_output_dim
            self.gru_layers.append(
                nn.GRU(
                    input_size=input_size,
                    hidden_size=hidden_dim,
                    batch_first=True,
                    bidirectional=bidirectional,
                )
            )
            self.norm_layers.append(nn.LayerNorm(gru_output_dim))

        # Layer-0 skip needs a projection when bidirectional: input_proj output
        # is hidden_dim but GRU output is 2*hidden_dim, so identity won't match.
        if skip_connections:
            self.skip_proj0 = (
                nn.Linear(hidden_dim, gru_output_dim, bias=False)
                if bidirectional
                else nn.Identity()
            )
        else:
            self.skip_proj0 = None

        if attn_type is not None:
            self.attention = get_attention_layer(attn_type, gru_output_dim)
        else:
            self.attention = None

        self.regressor = ParametricRegressor(
            gru_output_dim, reg_layers, reg_neurons, 1, dropout=dropout
        )

        # Init GRU-specific components only; regressor self-inits in its __init__.
        self.input_proj.apply(self.init_weights)
        for gru in self.gru_layers:
            gru.apply(self.init_weights)
        for norm in self.norm_layers:
            norm.apply(self.init_weights)
        if self.attention is not None:
            self.attention.apply(self.init_weights)
        if isinstance(self.skip_proj0, nn.Linear):
            self.skip_proj0.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.GRU):
            # GRU bias layout is (reset r, update z, new n), 3*hidden_size per
            # bias tensor. PyTorch GRU: h_t = (1 - z) * n + z * h_{t-1}, so a
            # positive update-gate bias biases the unit toward retaining
            # history — the GRU analog of LSTM's forget-bias-1 trick. We apply
            # it to bias_ih only (bias_ih + bias_hh are summed).
            for name, param in m.named_parameters():
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(param.data)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param.data)
                elif "bias_ih" in name:
                    nn.init.zeros_(param.data)
                    h = param.size(0) // 3
                    param.data[h : 2 * h].fill_(1.0)
                elif "bias_hh" in name:
                    nn.init.zeros_(param.data)

    def forward(self, x):
        # Input projection
        x = self.input_proj(x)
        current_out = x

        for i in range(self.num_layers):
            identity = current_out  # for the skip connections

            # GRU (fixed-length sequences → no packing needed)
            current_out, _ = self.gru_layers[i](current_out)

            # Normalization & Dropout
            current_out = self.norm_layers[i](current_out)

            if i < self.num_layers - 1:
                current_out = self.dropout(current_out)

            # Skip connection: project identity at layer 0 when bidirectional
            # so the residual is applied at every layer (layer 0 would otherwise
            # be silently skipped due to the hidden_dim vs 2*hidden_dim mismatch).
            if self.skip_proj0 is not None:
                if i == 0:
                    identity = self.skip_proj0(identity)
                current_out = current_out + identity

        # Readout
        if self.attention is not None:
            current_out = self.dropout(current_out)
            context_seq, _ = self.attention(current_out)

            if self.use_pooling:
                features = context_seq.mean(dim=1)  # global average pooling
            else:
                features = context_seq[:, -1]  # last timestep
        else:
            if self.use_pooling:
                features = current_out.mean(dim=1)  # mean pooling
            elif self.bidirectional:
                # Canonical biGRU readout: forward state at the last step +
                # backward state at the first step (both have seen all input).
                fwd = current_out[:, -1, : self.hidden_dim]
                bwd = current_out[:, 0, self.hidden_dim :]
                features = torch.cat([fwd, bwd], dim=-1)
            else:
                features = current_out[:, -1]

        # Regressor (Output: [Batch_Size])
        return self.regressor(features).squeeze(-1)
