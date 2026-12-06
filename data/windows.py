from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from features.channels import CHANNELS


# Loads all windows of the given matches. Returns (n, window, channel) float32.
def load_split(windows_dir: Path, match_ids: list[str], n_channels: int = len(CHANNELS)) -> np.ndarray:
    parts = []
    for mid in match_ids:
        x = pq.read_table(windows_dir / f"{mid}.parquet", columns=["x"]).column("x").combine_chunks()
        if len(x):
            parts.append(x.flatten().to_numpy().reshape(len(x), -1, n_channels))
    return np.concatenate(parts)


# Per-channel mean and std over all windows and ticks. Returns two (channel,) arrays.
def fit_norm(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x.mean(axis=(0, 1)), x.std(axis=(0, 1))
