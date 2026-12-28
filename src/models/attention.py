import torch
import torch.nn as nn


def get_attention_layer(attn_type, hidden_dim):
    if attn_type == "dot":
        return DotAttention(hidden_dim)
    elif attn_type == "general":
        return GeneralAttention(hidden_dim)
    elif attn_type == "additive":
        return AdditiveAttention(hidden_dim)
    else:
        return None


class DotAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(DotAttention, self).__init__()
        self.scaling = 1.0 / (hidden_dim ** 0.5)

    def forward(self, x, mask=None):
        scores = torch.bmm(x, x.transpose(1, 2)) * self.scaling

        if mask is not None:
            # mask shape: (batch, seq_len) -> (batch, 1, seq_len)
            scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights, x)
        return context, attn_weights


class GeneralAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(GeneralAttention, self).__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.scaling = 1.0 / (hidden_dim ** 0.5)

    def forward(self, x, mask=None):
        wa = self.W(x)
        scores = torch.bmm(wa, x.transpose(1, 2)) * self.scaling

        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights, x)
        return context, attn_weights


class AdditiveAttention(nn.Module):
    def __init__(self, hidden_dim, attn_dim=None):

        super(AdditiveAttention, self).__init__()

        if attn_dim is None:
            attn_dim = hidden_dim
        self.W_q = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, x, mask=None):
        q = self.W_q(x).unsqueeze(2)
        k = self.W_k(x).unsqueeze(1)
        energy = torch.tanh(q + k)
        scores = self.v(energy).squeeze(-1)

        if mask is not None:
            # Masking the columns (keys)
            scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights, x)
        return context, attn_weights
