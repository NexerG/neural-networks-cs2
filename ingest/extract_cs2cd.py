import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from features.channels import (CHANNELS, CONTEXT_CHANNELS, LEAD, TICK_RATE, context_channels, eye_positions,
                               kill_channels)
from ingest.extract_windows import CONTEXT_META_COLS, hms, setup_logging, track_slice

TICK_COLS = ["tick", "steamid", "X", "Y", "Z", "pitch", "yaw", "duck_amount", "is_alive", "team_num",
             "total_rounds_played"]
TRACK_COLS = ["tick", "x_pos", "y_pos", "z_pos", "phi_ang", "theta_ang", "duck_amount"]
RENAME = {"X": "x_pos", "Y": "y_pos", "Z": "z_pos", "yaw": "theta_ang"}
META_COLS = ["match_id", "map", "avg_rank", "round", "kill_tick", "attacker", "victim", "weapon", "headshot",
             "cheater"]
FOLDERS = {"with_cheater_present": "w", "no_cheater_present": "n"}

log = logging.getLogger("extract")


# (match_id, path without suffix) for every CS2CD match, w<N> / n<N> by folder.
def match_files(root: Path) -> list[tuple[str, Path]]:
    return [(f"{prefix}{p.stem}", p.with_suffix("")) for folder, prefix in FOLDERS.items()
            for p in sorted((root / folder).glob("*.json"), key=lambda q: int(q.stem))]


# Kill-centred killer windows for one CS2CD match. Returns (shard table or None if ineligible, counts).
def extract_match(match_id: str, base: Path, before: int, after: int,
                  context: bool = False) -> tuple[pa.Table | None, Counter]:
    ev = json.loads(base.with_suffix(".json").read_text())
    ctx_cols = ["spotted", "accuracy_penalty"] if context else []
    ticks = pq.read_table(base.with_suffix(".parquet"), columns=TICK_COLS + ctx_cols).to_pandas()
    n_players = ticks["steamid"].nunique()
    if n_players != 10:
        return None, Counter(players=n_players)

    info = ev["CSstats_info"][0]
    rank = pd.to_numeric(info.get("avg_rank"), errors="coerce")
    avg_rank = 0.0 if pd.isna(rank) else float(rank)
    cheaters = {c["steamid"] for c in ev.get("cheaters", [])}
    team = ticks.pivot(index="tick", columns="steamid", values="team_num")
    rounds = ticks.groupby("tick")["total_rounds_played"].first()
    alive = ticks[ticks["is_alive"]].rename(columns=RENAME).sort_values(["steamid", "tick"])
    alive["phi_ang"] = 90.0 + alive["pitch"]
    tracks = {pid: {c: g[c].to_numpy() for c in TRACK_COLS + ctx_cols} for pid, g in alive.groupby("steamid")}
    fires = pd.DataFrame(ev.get("weapon_fire", []), columns=["tick", "user_steamid"] + (
        ["weapon", "silenced"] if context else []))
    fire_ticks = {pid: g["tick"].to_numpy() for pid, g in fires.groupby("user_steamid")}
    restarts = np.sort([e["tick"] for e in ev.get("round_prestart", [])])
    if context:
        sil = fires["silenced"].to_numpy(bool) | fires["weapon"].str.contains("mp5sd").to_numpy(bool)
        loud_ticks = {pid: g["tick"].to_numpy() for pid, g in fires[~sil].groupby("user_steamid")}
        sil_ticks = {pid: g["tick"].to_numpy() for pid, g in fires[sil].groupby("user_steamid")}
        blinds = pd.DataFrame(ev.get("player_blind", []), columns=["tick", "user_steamid", "blind_duration"])
        blind_ev = {pid: list(zip(g["tick"], g["blind_duration"])) for pid, g in blinds.groupby("user_steamid")}

    def team_at(pid: str, tick: int) -> float | None:
        v = team.at[tick, pid] if tick in team.index and pid in team.columns else np.nan
        return None if pd.isna(v) else v

    rows, xs, counts = [], [], Counter()
    for d in ev.get("player_death", []):
        att, vic, tick = d["attacker_steamid"], d["user_steamid"], d["tick"]
        if d["weapon"] == "world" or not att:
            counts["world"] += 1
            continue
        if not vic:
            counts["victim_unknown"] += 1
            continue
        att_team, vic_team = team_at(att, tick - 1), team_at(vic, tick - 1)
        if att_team is None or vic_team is None:
            counts["team_unknown"] += 1
            continue
        if att == vic:
            counts["suicide"] += 1
            continue
        if att_team == vic_team:
            counts["teamkill"] += 1
            continue
        start, stop = tick - before - LEAD, tick + after
        later = restarts[restarts > tick]
        cut = int(min(stop, later[0])) if len(later) else stop
        a = track_slice(tracks.get(att), start, cut)
        if a is None:
            counts["attacker_gap"] += 1
            continue
        if cut < stop:
            counts["restart_cut"] += 1
            a = {k: np.concatenate([v, np.repeat(v[-1:], stop - cut)]) for k, v in a.items()}
        v = track_slice(tracks.get(vic), start, tick)
        if v is None:
            counts["victim_gap"] += 1
            continue
        vic_eye = eye_positions(v["x_pos"], v["y_pos"], v["z_pos"], v["duck_amount"])
        vic_eye = np.concatenate([vic_eye, np.repeat(vic_eye[-1:], stop - tick, axis=0)])
        firing = np.isin(np.arange(start, stop), fire_ticks.get(att, [])).astype(np.float64)
        firing[cut - start:] = 0.0
        x = kill_channels(a, vic_eye, firing)
        extra = []
        if context:
            flashed = np.zeros(stop - start)
            for bt, bd in blind_ev.get(att, []):
                flashed[max(bt - start, 0):max(bt + int(np.ceil(bd * TICK_RATE)) - start, 0)] = 1.0
            flashed[cut - start:] = 0.0
            vic_span = np.arange(start, tick)
            c, reaction = context_channels(a, v, v["spotted"], np.isin(vic_span, loud_ticks.get(vic, [])),
                                           np.isin(vic_span, sil_ticks.get(vic, [])), firing, flashed,
                                           a["accuracy_penalty"], d["penetrated"] > 0, bool(d["thrusmoke"]))
            x = np.concatenate([x, c], axis=1)
            extra = [int(d["penetrated"]), reaction]
        if not np.isfinite(x).all():
            counts["nonfinite"] += 1
            continue
        xs.append(x)
        rows.append([match_id, info["map"], avg_rank, int(rounds.asof(tick)) + 1, tick,
                     int(att.split("_")[1]), int(vic.split("_")[1]), d["weapon"], bool(d["headshot"]),
                     int(att in cheaters)] + extra)

    cols = META_COLS + CONTEXT_META_COLS if context else META_COLS
    n_ch = len(CHANNELS) + len(CONTEXT_CHANNELS) if context else len(CHANNELS)
    table = pa.Table.from_pandas(pd.DataFrame(rows, columns=cols), preserve_index=False)
    flat = np.stack(xs).ravel() if xs else np.zeros(0, np.float32)
    x_col = pa.FixedSizeListArray.from_arrays(pa.array(flat), (before + after) * n_ch)
    return table.append_column("x", x_col), counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "extract.log")

    matches = match_files(Path(cfg["cs2cd_root"]))
    n = len(matches)
    log.info(f"{n} matches under {cfg['cs2cd_root']} -> {out_dir}")
    totals, failed, ineligible, done = Counter(), [], 0, 0
    t0 = time.monotonic()
    for i, (match_id, base) in enumerate(matches, 1):
        out = out_dir / f"{match_id}.parquet"
        if out.exists():
            continue
        t = time.monotonic()
        try:
            table, counts = extract_match(match_id, base, cfg["ticks_before"], cfg["ticks_after"],
                                          cfg.get("context", False))
        except Exception as e:
            failed.append(match_id)
            log.error(f"[{i}/{n}] {match_id} FAILED: {e!r}")
            continue
        done += 1
        elapsed = time.monotonic() - t0
        eta = hms(elapsed / done * (n - i))
        if table is None:
            ineligible += 1
            log.info(f"[{i}/{n}] {match_id} ineligible {dict(counts)} | elapsed {hms(elapsed)} eta {eta}")
            continue
        tmp = out.with_suffix(".tmp")
        pq.write_table(table, tmp)
        tmp.replace(out)
        totals.update(counts)
        totals["windows"] += table.num_rows
        log.info(f"[{i}/{n}] {match_id} windows={table.num_rows} drops={dict(counts)} "
                 f"{time.monotonic() - t:.1f}s | elapsed {hms(elapsed)} eta {eta}")

    windows = totals.pop("windows", 0)
    log.info(f"done in {hms(time.monotonic() - t0)}: {done} matches processed, {windows} windows, "
             f"drops {dict(totals)}, {ineligible} ineligible, {len(failed)} failed")
    for m in failed:
        log.info(f"failed: {m}")


if __name__ == "__main__":
    main()
