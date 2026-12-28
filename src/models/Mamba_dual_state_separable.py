import torch
import torch.nn as nn
from mamba_ssm import Mamba2
from typing import Optional

from .attention_gating import get_gating_attention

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

#======================================================================#

class ChannelMixingMLP(nn.Module):
    def __init__(self, d_model: int, expansion_factor: int = 2, dropout: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * expansion_factor),
            nn.LayerNorm(d_model * expansion_factor),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion_factor, d_model),
            nn.Dropout(dropout)
        )
        
        self.apply(self.init_weights)
    
    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class SeparableMambaBlock(nn.Module):
    """Temporal Mixing (Mamba) + Channel Mixing (MLP)"""
    def __init__(self, d_model: int, d_state: int, d_conv: int = 4, expand: int = 2, dropout: float = 0.0,
                 headdim: int = 64, chunk_size: int = 256):
        super().__init__()
        
        # 1. Temporal Part
        self.norm1 = nn.LayerNorm(d_model)
        self.temporal_mixer = Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                                     headdim=headdim, chunk_size=chunk_size)
        self.dropout_temp = nn.Dropout(dropout)
        
        # 2. Channel Part
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mixer = ChannelMixingMLP(d_model=d_model, expansion_factor=2, dropout=dropout)

    def forward(self, x):
        # Step 1: mixing along time
        residual = x
        x_normed = self.norm1(x)
        x_temporal = self.temporal_mixer(x_normed)
        x_temporal = self.dropout_temp(x_temporal)
        x = residual + x_temporal
        
        # Step 2: mixing across the features
        residual = x
        x_normed = self.norm2(x)
        x_channel = self.channel_mixer(x_normed)
        x = residual + x_channel
        
        return x


class MambaDualStateSeparable_model(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_layers: int,
        d_state_short: int = 16,
        d_state_long: int = 64,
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
        
        # --- Multi-Scale & Separable Branches ---
        self.mamba_short = nn.ModuleList([
            SeparableMambaBlock(d_model, d_state_short, d_conv, expand, dropout, headdim, chunk_size)
            for _ in range(num_layers)
        ])
        
        self.mamba_long = nn.ModuleList([
            SeparableMambaBlock(d_model, d_state_long, d_conv, expand, dropout, headdim, chunk_size)
            for _ in range(num_layers)
        ])
        
        self.norm_short = nn.LayerNorm(d_model)
        self.norm_long = nn.LayerNorm(d_model)
        
        # --- Gating Attention & Fusion ---
        fused_dim = d_model * 2  
        if attn_type is not None and str(attn_type).lower() != "none":
            self.attention = get_gating_attention(attn_type, fused_dim)
        else:
            self.attention = None
            
        # --- Regressor ---
        self.regressor = ParametricRegressor(
            hidden_dim=fused_dim, 
            n_layers=reg_layers, 
            n_neurons=reg_neurons, 
            out_dim=1, 
            dropout=dropout
        )
        
    #======================================================#
        self.apply_custom_init()

    def init_weights(self, m):
        # Xavier for the Mamba interface, Kaiming for the MLPs
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def apply_custom_init(self):
        # Only re-init components whose target differs from PyTorch defaults.
        # LayerNorm defaults are already ones/zeros — re-applying init_weights
        # to them is a no-op. ChannelMixingMLP self-inits in its __init__
        # (kaiming_uniform, fan_in) and we let it keep that init. Mamba2 keeps
        # its own; the regressor self-inits.
        self.input_proj.apply(self.init_weights)
        if self.attention is not None:
            self.attention.apply(self.init_weights)
    #======================================================#

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = self.input_proj(x)
        x_proj = self.layer_norm(x_proj)
        x_proj = self.dropout(x_proj)

        # Branch A (Short)
        x_short = x_proj
        for layer in self.mamba_short:
            x_short = layer(x_short)
        x_short = self.norm_short(x_short)

        # Branch B (Long)
        x_long = x_proj
        for layer in self.mamba_long:
            x_long = layer(x_long)
        x_long = self.norm_long(x_long)

        # Fusion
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
