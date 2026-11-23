import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from features.channels import CHANNELS_32HZ, csgo_to_32hz


# One chunk of players (players, engagements, 192, 5) as a table of 32 Hz windows.
def chunk_table(a: np.ndarray, first_player: int, label: int) -> pa.Table:
    n_players, n_eng, window = a.shape[:3]
    x = csgo_to_32hz(a.reshape(-1, window, a.shape[3]))
    x_col = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), window * len(CHANNELS_32HZ))
    return pa.table({"player": np.repeat(np.arange(first_player, first_player + n_players, dtype=np.int32), n_eng),
                     "label": np.full(n_players * n_eng, label, dtype=np.int8),
                     "engagement": np.tile(np.arange(n_eng, dtype=np.int8), n_players),
                     "x": x_col})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    out = Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    step, first, writer = cfg["chunk_players"], 0, None
    for path, label in [(cfg["cheaters"], 1), (cfg["legit"], 0)]:
        a = np.load(path, mmap_mode="r")
        for i in range(0, len(a), step):
            table = chunk_table(np.asarray(a[i:i + step]), first + i, label)
            writer = writer or pq.ParquetWriter(out, table.schema)
            writer.write_table(table)
        print(f"{path}: {len(a)} players, label {label}")
        first += len(a)
    writer.close()


if __name__ == "__main__":
    main()
