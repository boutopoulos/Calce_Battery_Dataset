import torch
import torch.nn as nn


def get_gating_attention(attn_type, hidden_dim):
    if attn_type == "dot":
        return DotAttentionGating(hidden_dim)
    elif attn_type == "general":
        return GeneralAttentionGating(hidden_dim)
    elif attn_type == "additive":
        return AdditiveAttentionGating(hidden_dim)
    return None


class DotAttentionGating(nn.Module):
    """Pooling head: scores_t = (x_t . q) / sqrt(H), q is a learned vector."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.query = nn.Parameter(torch.empty(hidden_dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.scaling = 1.0 / (hidden_dim ** 0.5)

    def forward(self, x, mask=None):
        # scores shape: (batch, seq)
        scores = (x @ self.query) * self.scaling

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return x * weights, weights


class GeneralAttentionGating(nn.Module):
    """Pooling head: scores_t = ((W x_t) . q) / sqrt(H), q is a learned vector."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.query = nn.Parameter(torch.empty(hidden_dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.scaling = 1.0 / (hidden_dim ** 0.5)

    def forward(self, x, mask=None):
        wa = self.W(x)
        scores = (wa @ self.query) * self.scaling

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return x * weights, weights


class AdditiveAttentionGating(nn.Module):
    """Pooling head, Bahdanau-style: scores_t = v . tanh(q + W_k x_t).

    The query q is a single learned vector in attn_dim space (broadcast across
    the time axis). This is the proper additive analog of the dot/general
    gating modules above — all three share the "single learned query attends
    over time" pattern, differing only in the scoring function.
    """

    def __init__(self, hidden_dim, attn_dim=None):
        super().__init__()
        attn_dim = attn_dim or hidden_dim
        self.W_k = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)
        self.query = nn.Parameter(torch.empty(attn_dim))
        nn.init.trunc_normal_(self.query, std=0.02)

    def forward(self, x, mask=None):
        # query: (attn_dim,), broadcasts over batch and time.
        energy = torch.tanh(self.query + self.W_k(x))
        scores = self.v(energy).squeeze(-1)

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return x * weights, weights
