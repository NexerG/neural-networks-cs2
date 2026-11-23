import torch
from torch import nn

from models.cnn_ae import DOWNSAMPLE_STEPS, dilated_stack


# Dilated 1D CNN window encoder with attention pooling over a bag of windows.
class CnnMil(nn.Module):
    def __init__(self, n_channels: int, width: int, dilations: list[int], attn_dim: int):
        super().__init__()
        down = []
        for _ in range(DOWNSAMPLE_STEPS):
            down += [nn.Conv1d(width, width, 4, stride=2, padding=1), nn.ReLU()]
        self.encoder = nn.Sequential(nn.Conv1d(n_channels, width, 3, padding=1), nn.ReLU(),
                                     *dilated_stack(width, dilations), *down)
        self.attention = nn.Sequential(nn.Linear(width, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))
        self.head = nn.Linear(width, 1)

    # x (batch, bag, window, channel), mask (batch, bag) True on real windows.
    # Returns logits (batch,) and attention weights (batch, bag).
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, w, c = x.shape
        h = self.encoder(x.reshape(b * n, w, c).transpose(1, 2)).mean(dim=2).reshape(b, n, -1)  # (batch, bag, width)
        a = self.attention(h).squeeze(2).masked_fill(~mask, float("-inf")).softmax(dim=1)
        return self.head((a.unsqueeze(2) * h).sum(dim=1)).squeeze(1), a
