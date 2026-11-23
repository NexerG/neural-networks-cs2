import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SEED = 0
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
FOLDERS = {"w": "reviewed", "n": "unreviewed"}


# Builds the match-disjoint CS2CD split once, 70/15/15 within each folder.
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", default="data/cs2cd_split_manifest.json")
    args = ap.parse_args()
    windows_dir, out = Path(args.windows), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; the split is built once")

    meta = {}
    for shard in sorted(windows_dir.glob("*.parquet")):
        t = pq.read_table(shard, columns=["attacker", "cheater", "avg_rank", "map"]).to_pandas()
        if len(t):
            bags = t.groupby("attacker")["cheater"].first()
            meta[shard.stem] = {"bags": len(bags), "cheater_bags": int(bags.sum()), "windows": len(t),
                                "avg_rank": float(t["avg_rank"].iloc[0]), "map": t["map"].iloc[0]}

    rng = np.random.default_rng(SEED)
    splits = {k: [] for k in FRACTIONS}
    for prefix in FOLDERS:
        ids = sorted((m for m in meta if m[0] == prefix), key=lambda m: int(m[1:]))
        perm = rng.permutation(len(ids))
        n_train, n_val = round(FRACTIONS["train"] * len(ids)), round(FRACTIONS["val"] * len(ids))
        splits["train"] += [ids[i] for i in perm[:n_train]]
        splits["val"] += [ids[i] for i in perm[n_train:n_train + n_val]]
        splits["test"] += [ids[i] for i in perm[n_train + n_val:]]
    splits = {k: sorted(v) for k, v in splits.items()}
    sets = [set(s) for s in splits.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(s) for s in sets) == len(meta)

    out.write_text(json.dumps({"seed": SEED, "fractions": FRACTIONS, "stratified_by": "folder (w / n)",
                               "windows_dir": str(windows_dir), "splits": splits}, indent=1))
    print(f"{len(meta)} matches with windows -> {out}")
    for name, s in splits.items():
        bags, ch = sum(meta[m]["bags"] for m in s), sum(meta[m]["cheater_bags"] for m in s)
        ranks = np.array([meta[m]["avg_rank"] for m in s if meta[m]["avg_rank"] > 0])
        q = np.quantile(ranks, [0.25, 0.5, 0.75])
        maps = {}
        for m in s:
            maps[meta[m]["map"]] = maps.get(meta[m]["map"], 0) + 1
        print(f"{name:5s} matches {len(s):3d} (w {sum(m[0] == 'w' for m in s)}, n {sum(m[0] == 'n' for m in s)}) | "
              f"windows {sum(meta[m]['windows'] for m in s):6d} | bags {bags:5d}, cheater {ch:4d} ({ch / bags:.1%}) | "
              f"premier {len(ranks)} q25/q50/q75 {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}")
        print("      maps " + ", ".join(f"{k} {v}" for k, v in sorted(maps.items())))


if __name__ == "__main__":
    main()
