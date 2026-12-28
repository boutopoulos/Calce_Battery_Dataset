import torch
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
            self.dropouts.append(nn.Dropout(dropout))
            
            input_d = current_d
            current_d = max(16, current_d//2)
            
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
            x= self.dropouts[i](x)
        return self.final_layer(x)
    
#======================================================================#
class ResidualMambaBlock(nn.Module):
    def __init__(self, d_model, d_state, d_conv=4, expand=2, dropout=0.1,
                 headdim=64, chunk_size=256):
        super().__init__()
        
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba2(
            d_model=d_model, 
            d_state=d_state, 
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            chunk_size=chunk_size,
            )
        self.dropout = nn.Dropout(p=dropout)
        
    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.mamba(x)
        x = self.dropout(x)
        return residual + x
    
#======================================================================#

class MambaDualState_model(nn.Module):
    def __init__(
        self,
        input_dim,
        d_model,
        num_layers,
        d_state_short,
        d_state_long,
        d_conv,
        expand,
        dropout,
        attn_type,
        reg_layers,
        reg_neurons,
        use_pooling=False,
        headdim=64,
        chunk_size=256,
    ):
        super().__init__()

        self.use_pooling = use_pooling
        self.dropout = nn.Dropout(dropout)

        self.input_proj = nn.Linear(input_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Branch A
        self.mamba_short = nn.ModuleList([
            ResidualMambaBlock(
                d_model,
                d_state_short,
                d_conv,
                expand,
                dropout,
                headdim,
                chunk_size,
            ) for _ in range(num_layers)
        ])
        # Branch B
        self.mamba_long = nn.ModuleList([
            ResidualMambaBlock(
                d_model,
                d_state_long,
                d_conv, 
                expand,
                dropout,
                headdim,
                chunk_size,
            ) for _ in range(num_layers)
        ])
        
        self.norm_short = nn.LayerNorm(d_model)
        self.norm_long = nn.LayerNorm(d_model)
        
        fused_dim = d_model*2
        if attn_type is not None:
            self.attention = get_gating_attention(attn_type, fused_dim)
        else:
            self.attention = None
            
        self.regressor = ParametricRegressor(
            hidden_dim = fused_dim,
            n_layers = reg_layers,
            n_neurons = reg_neurons,
            out_dim = 1,
            dropout = dropout
        )
        
    #======================================================#
        self.apply_custom_init()

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def apply_custom_init(self):
        # Only re-init components whose target differs from PyTorch defaults.
        # LayerNorm defaults are already ones/zeros — re-applying init_weights
        # to them is a no-op. Mamba2 keeps its own init; the regressor
        # self-inits in its __init__.
        self.input_proj.apply(self.init_weights)
        if self.attention is not None:
            self.attention.apply(self.init_weights)
    #======================================================#
    def forward(self, x):
        x_proj = self.input_proj(x)
        x_proj = self.layer_norm(x_proj)
        x_proj = self.dropout(x_proj)

        x_short = x_proj
        for layer in self.mamba_short:
            x_short = layer(x_short)
        x_short = self.norm_short(x_short)

        x_long = x_proj
        for layer in self.mamba_long:
            x_long = layer(x_long)
        x_long = self.norm_long(x_long)

        x_fused = torch.cat([x_short, x_long], dim=-1)

        if self.attention is not None:
            x_fused = self.dropout(x_fused)
            x_gated, _ = self.attention(x_fused)
            features = x_gated.sum(dim=1)  # softmax-weighted average
        elif self.use_pooling:
            features = x_fused.mean(dim=1)  # global average pooling
        else:
            # Last timestep — Mamba is causal so this is well-defined.
            features = x_fused[:, -1]

        return self.regressor(features).squeeze(-1)
