import argparse
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from features.channels import CHANNELS, LEAD, eye_positions, kill_channels

VECTOR_COLS = ["tick", "player_id_fixed", "x_pos", "y_pos", "z_pos", "phi_ang", "theta_ang", "duck_amount"]
DEATH_COLS = ["round", "tick", "player_id_fixed", "attacker_id_fixed", "player_team_code",
              "attacker_team_code", "weapon_name", "is_headshot"]
META_COLS = ["match_id", "map", "avg_rank", "round", "kill_tick", "attacker", "victim", "weapon", "headshot"]

log = logging.getLogger("extract")


def setup_logging(log_path: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def match_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/*/*/*/player_vector"))


# Rows of one player's track covering ticks [start, stop), or None if any tick is missing.
def track_slice(track: dict[str, np.ndarray] | None, start: int, stop: int) -> dict[str, np.ndarray] | None:
    if track is None:
        return None
    ticks = track["tick"]
    i = int(np.searchsorted(ticks, start))
    j = i + stop - start
    if j > len(ticks) or ticks[i] != start or ticks[j - 1] != stop - 1:
        return None
    return {k: a[i:j] for k, a in track.items()}


# Kill-centred killer windows for one match. Returns (shard table or None if ineligible, counts).
def extract_match(mdir: Path, before: int, after: int) -> tuple[pa.Table | None, Counter]:
    header = pq.read_table(mdir / "header", columns=["map_name", "tick_rate", "t_starters_avg_rank",
                                                      "ct_starters_avg_rank"]).to_pylist()[0]
    vec = pq.read_table(mdir / "player_vector", columns=VECTOR_COLS).to_pandas()
    n_players = vec["player_id_fixed"].nunique()
    if n_players != 10 or header["tick_rate"] != 64:
        return None, Counter(players=n_players, tick_rate=header["tick_rate"])

    deaths = pq.read_table(mdir / "player_death", columns=DEATH_COLS).to_pandas()
    fires = pq.read_table(mdir / "weapon_fire", columns=["tick", "player_id_fixed"]).to_pandas()
    vec = vec.sort_values(["player_id_fixed", "tick"])
    tracks = {int(pid): {c: g[c].to_numpy() for c in VECTOR_COLS if c != "player_id_fixed"}
              for pid, g in vec.groupby("player_id_fixed")}
    fire_ticks = {int(pid): g["tick"].to_numpy() for pid, g in fires.groupby("player_id_fixed")}
    states = pq.read_table(mdir / "round_state", columns=["tick", "event_type"]).to_pandas()
    restarts = np.sort(states.loc[states["event_type"] == "round_start", "tick"].to_numpy())
    avg_rank = (header["t_starters_avg_rank"] + header["ct_starters_avg_rank"]) / 2

    rows, xs, counts = [], [], Counter()
    for d in deaths.itertuples(index=False):
        if pd.isna(d.attacker_id_fixed):
            counts["world"] += 1
            continue
        if pd.isna(d.player_id_fixed):
            counts["victim_unknown"] += 1
            continue
        if pd.isna(d.attacker_team_code) or pd.isna(d.player_team_code):
            counts["team_unknown"] += 1
            continue
        att_id, vic_id = int(d.attacker_id_fixed), int(d.player_id_fixed)
        if att_id == vic_id:
            counts["suicide"] += 1
            continue
        if d.attacker_team_code == d.player_team_code:
            counts["teamkill"] += 1
            continue
        start, stop = d.tick - before - LEAD, d.tick + after
        later = restarts[restarts > d.tick]
        cut = int(min(stop, later[0])) if len(later) else stop
        att = track_slice(tracks.get(att_id), start, cut)
        if att is None:
            counts["attacker_gap"] += 1
            continue
        if cut < stop:
            counts["restart_cut"] += 1
            att = {k: np.concatenate([a, np.repeat(a[-1:], stop - cut)]) for k, a in att.items()}
        vic = track_slice(tracks.get(vic_id), start, d.tick)
        if vic is None:
            counts["victim_gap"] += 1
            continue
        vic_eye = eye_positions(vic["x_pos"], vic["y_pos"], vic["z_pos"], vic["duck_amount"])
        vic_eye = np.concatenate([vic_eye, np.repeat(vic_eye[-1:], stop - d.tick, axis=0)])
        firing = np.isin(np.arange(start, stop), fire_ticks.get(att_id, [])).astype(np.float64)
        firing[cut - start:] = 0.0
        x = kill_channels(att, vic_eye, firing)
        if not np.isfinite(x).all():
            counts["nonfinite"] += 1
            continue
        xs.append(x)
        rows.append([mdir.name, header["map_name"], avg_rank, d.round, d.tick, att_id, vic_id,
                     d.weapon_name, d.is_headshot])

    table = pa.Table.from_pandas(pd.DataFrame(rows, columns=META_COLS), preserve_index=False)
    flat = np.stack(xs).ravel() if xs else np.zeros(0, np.float32)
    x_col = pa.FixedSizeListArray.from_arrays(pa.array(flat), (before + after) * len(CHANNELS))
    return table.append_column("x", x_col), counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "extract.log")

    matches = match_dirs(Path(cfg["csds_root"]))
    n = len(matches)
    log.info(f"{n} matches under {cfg['csds_root']} -> {out_dir}")
    totals, failed, ineligible, done = Counter(), [], 0, 0
    t0 = time.monotonic()
    for i, mdir in enumerate(matches, 1):
        out = out_dir / f"{mdir.name}.parquet"
        if out.exists():
            continue
        t = time.monotonic()
        try:
            table, counts = extract_match(mdir, cfg["ticks_before"], cfg["ticks_after"])
        except Exception as e:
            failed.append(mdir.name)
            log.error(f"[{i}/{n}] {mdir.name} FAILED: {e!r}")
            continue
        done += 1
        elapsed = time.monotonic() - t0
        eta = hms(elapsed / done * (n - i))
        if table is None:
            ineligible += 1
            log.info(f"[{i}/{n}] {mdir.name} ineligible {dict(counts)} | elapsed {hms(elapsed)} eta {eta}")
            continue
        tmp = out.with_suffix(".tmp")
        pq.write_table(table, tmp)
        tmp.replace(out)
        totals.update(counts)
        totals["windows"] += table.num_rows
        log.info(f"[{i}/{n}] {mdir.name} windows={table.num_rows} drops={dict(counts)} "
                 f"{time.monotonic() - t:.1f}s | elapsed {hms(elapsed)} eta {eta}")

    windows = totals.pop("windows", 0)
    log.info(f"done in {hms(time.monotonic() - t0)}: {done} matches processed, {windows} windows, "
             f"drops {dict(totals)}, {ineligible} ineligible, {len(failed)} failed")
    for m in failed:
        log.info(f"failed: {m}")


if __name__ == "__main__":
    main()
