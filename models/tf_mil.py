import torch
from torch import nn

from models.tf_ae import TickEncoder


# Transformer window encoder with attention pooling over a bag of windows.
class TransformerMil(nn.Module):
    def __init__(self, n_channels: int, d_model: int, heads: int, ff: int, layers: int, attn_dim: int):
        super().__init__()
        self.encoder = TickEncoder(n_channels, d_model, heads, ff, layers)
        self.attention = nn.Sequential(nn.Linear(d_model, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))
        self.head = nn.Linear(d_model, 1)

    # x (batch, bag, window, channel), mask (batch, bag) True on real windows.
    # Returns logits (batch,) and attention weights (batch, bag).
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = x.new_zeros(*mask.shape, self.head.in_features)  # (batch, bag, d_model)
        h[mask] = self.encoder(x[mask]).mean(dim=1)
        a = self.attention(h).squeeze(2).masked_fill(~mask, float("-inf")).softmax(dim=1)
        return self.head((a.unsqueeze(2) * h).sum(dim=1)).squeeze(1), a
