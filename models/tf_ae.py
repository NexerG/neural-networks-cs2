import math

import torch
from torch import nn

POOL = 8


# Sine/cosine position codes. Returns (window, d_model).
def positions(window: int, d_model: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(window, device=device).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d_model, 2, device=device) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(window, d_model, device=device)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


# Pre-norm Transformer layers over (batch, window, d_model).
def layer_stack(d_model: int, heads: int, ff: int, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout=0.0, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)


# Per-tick embedding plus position codes through Transformer layers. (batch, window, channel) -> (batch, window, d_model).
class TickEncoder(nn.Module):
    def __init__(self, n_channels: int, d_model: int, heads: int, ff: int, layers: int):
        super().__init__()
        self.embed = nn.Linear(n_channels, d_model)
        self.layers = layer_stack(d_model, heads, ff, layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        return self.layers(h + positions(h.shape[1], h.shape[2], h.device))


# Transformer autoencoder. (batch, window, n_channels) in, (batch, window, n_out) out; window divisible by 8.
class TransformerAutoencoder(nn.Module):
    def __init__(self, n_channels: int, d_model: int, heads: int, ff: int, layers: int, latent: int, n_out: int):
        super().__init__()
        self.enc = TickEncoder(n_channels, d_model, heads, ff, layers)
        self.to_latent = nn.Linear(d_model, latent)
        self.from_latent = nn.Linear(latent, d_model)
        self.dec = layer_stack(d_model, heads, ff, layers)
        self.out = nn.Linear(d_model, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)  # (batch, window, d_model)
        b, t, d = h.shape
        z = self.to_latent(h.reshape(b, t // POOL, POOL, d).mean(2))  # (batch, window / 8, latent)
        u = self.from_latent(z).repeat_interleave(POOL, dim=1)  # (batch, window, d_model)
        return self.out(self.dec(u + positions(t, d, u.device)))
