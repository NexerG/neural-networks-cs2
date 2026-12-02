import torch
from torch import nn


# Forward-only GRU window encoder with attention pooling over a bag of windows.
class GruMil(nn.Module):
    def __init__(self, n_channels: int, hidden: int, layers: int, attn_dim: int):
        super().__init__()
        self.encoder = nn.GRU(n_channels, hidden, layers, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(hidden, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))
        self.head = nn.Linear(hidden, 1)

    # x (batch, bag, window, channel), mask (batch, bag) True on real windows.
    # Returns logits (batch,) and attention weights (batch, bag).
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = x.new_zeros(*mask.shape, self.encoder.hidden_size)  # (batch, bag, hidden)
        h[mask] = self.encoder(x[mask])[0].mean(dim=1)
        a =self.attention(h).squeeze(2).masked_fill(~mask, float("-inf")).softmax(dim=1)
        return self.head((a.unsqueeze(2) * h).sum(dim=1)).squeeze(1), a
