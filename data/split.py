import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

SEED = 0
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


# Raw header match_date per match ID.
def match_dates(csds_root: Path) -> dict[str, str]:
    return {p.parent.name: pq.read_table(p, columns=["match_date"]).column(0)[0].as_py()
            for p in csds_root.glob("*/*/*/*/header")}


# Stops unless every copy of a match gives identical windows apart from match_id.
def assert_identical_shards(windows_dir: Path, mids: list[str]) -> None:
    tables = [pq.read_table(windows_dir / f"{m}.parquet").drop_columns(["match_id"]) for m in mids]
    if not all(t.equals(tables[0]) for t in tables[1:]):
        raise SystemExit(f"same match_date but different windows: {mids}")


# Builds the match-disjoint, deduplicated split manifest once from the extracted shards.
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/split_manifest.json")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    windows_dir, csds_root = Path(cfg["out_dir"]), Path(cfg["csds_root"])
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; the split is built once")

    # one canonical copy (lowest match ID) per match_date
    dates = match_dates(csds_root)
    groups = defaultdict(list)
    for shard in sorted(windows_dir.glob("*.parquet")):
        groups[dates[shard.stem]].append(shard.stem)
    for mids in groups.values():
        if len(mids) > 1:
            assert_identical_shards(windows_dir, mids)
    duplicates = sorted(m for mids in groups.values() for m in mids[1:])

    meta = {}
    for mids in groups.values():
        shard = windows_dir / f"{mids[0]}.parquet"
        n = pq.read_metadata(shard).num_rows
        if n:
            row = pq.read_table(shard, columns=["map", "avg_rank"]).slice(0, 1).to_pylist()[0]
            meta[shard.stem] = {"windows": n, **row}

    ids = sorted(meta)
    perm = np.random.default_rng(SEED).permutation(len(ids))
    n_train = round(FRACTIONS["train"] * len(ids))
    n_val = round(FRACTIONS["val"] * len(ids))
    splits = {"train": sorted(ids[i] for i in perm[:n_train]),
              "val": sorted(ids[i] for i in perm[n_train:n_train + n_val]),
              "test": sorted(ids[i] for i in perm[n_train + n_val:])}
    sets = [set(s) for s in splits.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(s) for s in sets) == len(ids)
    date_sets = [{dates[m] for m in s} for s in splits.values()]
    assert not (date_sets[0] & date_sets[1] or date_sets[0] & date_sets[2] or date_sets[1] & date_sets[2])

    out.write_text(json.dumps({"seed": SEED, "fractions": FRACTIONS, "windows_dir": str(windows_dir),
                               "dedup_key": "header.match_date", "duplicates_dropped": duplicates,
                               "splits": splits}, indent=1))
    print(f"{len(groups)} distinct matches ({len(duplicates)} duplicate copies dropped), "
          f"{len(ids)} with windows -> {out}")
    for name, s in splits.items():
        maps, ranks = {}, []
        for mid in s:
            maps[meta[mid]["map"]] = maps.get(meta[mid]["map"], 0) + 1
            ranks.append(meta[mid]["avg_rank"])
        nz = np.array([r for r in ranks if r > 0])
        q = np.quantile(nz, [0.25, 0.5, 0.75]) if len(nz) else [np.nan] * 3
        print(f"{name:5s} matches {len(s):4d} windows {sum(meta[m]['windows'] for m in s):7d} | "
              f"rank=0 {len(ranks) - len(nz):3d}, rank>0 q25/q50/q75 {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}")
        print("      maps " + ", ".join(f"{k} {v}" for k, v in sorted(maps.items())))


if __name__ == "__main__":
    main()
