import torch
from torch import nn

POOL = 8


# Forward-only GRU autoencoder. (batch, window, channel) in and out; window divisible by 8.
class GruAutoencoder(nn.Module):
    def __init__(self, n_channels: int, hidden: int, latent: int, layers: int):
        super().__init__()
        self.enc = nn.GRU(n_channels, hidden, layers, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, n_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.enc(x)  # (batch, window, hidden)
        b, t, _ = h.shape
        z = self.to_latent(h.reshape(b, t // POOL, POOL, -1).mean(2))  # (batch, window / 8, latent)
        d, _ = self.dec(self.from_latent(z).repeat_interleave(POOL, dim=1))
        return self.out(d)
