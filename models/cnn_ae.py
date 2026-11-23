import torch
from torch import nn

DOWNSAMPLE_STEPS = 3


def dilated_stack(width: int, dilations: list[int]) -> list[nn.Module]:
    layers = []
    for d in dilations:
        layers += [nn.Conv1d(width, width, 3, dilation=d, padding=d), nn.ReLU()]
    return layers


# Dilated 1D CNN autoencoder. (batch, window, channel) in and out; window divisible by 8.
class CnnAutoencoder(nn.Module):
    def __init__(self, n_channels: int, width: int, latent: int, dilations: list[int]):
        super().__init__()
        down, up = [], []
        for _ in range(DOWNSAMPLE_STEPS):
            down += [nn.Conv1d(width, width, 4, stride=2, padding=1), nn.ReLU()]
            up += [nn.ConvTranspose1d(width, width, 4, stride=2, padding=1), nn.ReLU()]
        self.encoder = nn.Sequential(nn.Conv1d(n_channels, width, 3, padding=1), nn.ReLU(),
                                     *dilated_stack(width, dilations), *down, nn.Conv1d(width, latent, 1))
        self.decoder = nn.Sequential(nn.Conv1d(latent, width, 1), nn.ReLU(), *up,
                                     *dilated_stack(width, dilations), nn.Conv1d(width, n_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x.transpose(1, 2))  # (batch, latent, window / 8)
        return self.decoder(z).transpose(1, 2)
