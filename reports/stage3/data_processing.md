# Data processing: from raw CS2 matches to training windows

This document describes every step between the raw dataset and the tensors the autoencoder trains on. Every number here comes from a log or script output listed under [Sources](#sources).

## 1. Source data

- **Dataset:** CSDS ("50GigDataset", Kaggle), stored at `Scraper/kaggle/50GigDataset/csds/YYYY/MM/DD/<match_id>/`.
- **Content:** 1,215 match folders. Each folder has one Parquet table per kind of data (per-tick player state, kills, shots, rounds, …).
- **Matches:** CS2 build 9842 for every folder, 64 tick, all competitive (2 are marked `unknown`). Match dates are 11 Nov to 14 Dec 2023.
- **Maps (all 1,215 folders):** Inferno 294, Mirage 270, Vertigo 148, Ancient 119, Nuke 109, Dust2 108, Overpass 93, Anubis 74.
- **Identity:** names and SteamIDs are redacted. `player_id_fixed` is a slot number 1–10 that is stable within one match but carries no identity across matches. As a result:
  - the dataset has **no cheater labels** (bans can't be looked up), so training is unsupervised;
  - the split can be disjoint by match but **not by player**.
- **Not used:** `holdout/` (office and wingman maps).

### Tables and columns used
| Table | Columns | Used for |
|---|---|---|
| `player_vector` (per tick, per living player) | tick, player_id_fixed, x/y/z position, phi_ang, theta_ang, duck_amount | aim and movement |
| `player_death` | round, tick, victim and attacker slot, both team codes, weapon, headshot | where windows are anchored |
| `weapon_fire` | tick, player slot | firing channel |
| `round_state` | tick, event_type | round resets |
| `header` | map, tick rate, average rank of both teams, match date | eligibility, metadata, duplicate detection |

Angle conventions: `theta_ang` is yaw in degrees; `phi_ang` is 90° minus pitch elevation.

## 2. Which matches are used

A match is used only if it has exactly 10 players and a 64-tick rate. 53 folders fail this: 49 have 9 players and 4 have 3, 5, 7 or 8 players. That leaves 1,162 eligible folders.

## 3. Duplicate matches

The 1,215 folders contain only **1,041 distinct matches**. 283 folders form 109 groups of copies (2 to 5 copies each) stored under different folder IDs. They were found because the first split put copies of the same match into both train and val (see [section 10](#10-history-and-mistakes)).

**The copies were checked to be exact.** In all 109 groups:

| What was compared | Result |
|---|---|
| 25 of the 31 files, including every event table (`player_death`, `weapon_fire`, `round_state`, …) | byte-identical |
| `header` | byte-identical in 108 groups. In 1 group only `providence` differs (`user` vs `auto`: the match was uploaded once by a user and once collected automatically) |
| `player_vector`, `player_status`, `player_info` | every column identical once rows are sorted. Only the row order and pandas' stored row number differ |
| `player_personal` | identical once rows are sorted, except the redacted `steam_id` letters, which are assigned in a different order |
| `csds` (dataset bookkeeping) | differs only in the folder's own ID, the processing-job ID and time, and storage paths |

**Duplicate key:** `header.match_date` has exactly one value per real match. `demo_id` and `sharecode` are both "redacted" in every match, so they can't be used.

**Handling:** one copy is kept per match (the lowest folder ID). The others are listed as `duplicates_dropped` in the split manifest. The split script also stops if any two copies produce different windows.

## 4. Engagement windows

Each training example is one **window** around one kill, seen from the **killer's** side.

- **Anchor:** the kill tick from `player_death`.
- **Length:** 320 ticks before the kill plus 64 after, which is **384 ticks (5 s + 1 s at 64 tick)**. The kill is at index 320.
- **Shape:** each window is a `(384, 9)` table of numbers, i.e. 384 ticks × 9 channels.
- **Lead-in:** 3 extra ticks before the window are read so that differences (speed, acceleration, jerk) exist at the first tick. They are then discarded.

**Why kills:** windows centred on the moment an enemy first becomes visible would need per-player line-of-sight, i.e. our own ray-casting against the map; the dataset's `is_spotted` is team-level only. Kills are exact, already-labelled events.

**Victim view:** the victim's aim toward their killer is planned as test 2. It needs its own alignment, because a victim has no data after death.

## 5. Channels

| # | Channel | Definition | Unit |
|---|---|---|---|
| 0 | `d_yaw` | change in yaw since the previous tick, wrapped to [−180, 180) | deg/tick |
| 1 | `d_pitch` | change in pitch elevation | deg/tick |
| 2 | `ang_speed` | √(d_yaw² + d_pitch²) | deg/tick |
| 3 | `ang_accel` | change in ang_speed | deg/tick² |
| 4 | `ang_jerk` | change in ang_accel | deg/tick³ |
| 5 | `xhair_err` | angle between the killer's view direction and the line from the killer's eye to the victim's eye | deg |
| 6 | `d_xhair_err` | change in xhair_err | deg/tick |
| 7 | `firing` | 1 on ticks where the killer fired (any weapon), else 0 | 0/1 |
| 8 | `speed_2d` | horizontal speed from position changes × 64 | units/s |

- **Eye height** is the origin's z plus 64.06 units standing, or 46.04 fully crouched, interpolated by `duck_amount`.
- **Convention check:** on three test matches, the median `xhair_err` at the kill tick was 2–3°, so killers are looking at their victims as expected.
- **Victim after death:** the victim has no rows from the kill tick on, so their eye position is held at their last row (kill − 1) for the rest of the window.

## 6. Round resets

When a round restarts, every player still alive is moved to their spawn point in a single tick and frozen. For a kill made in the seconds after the round was already decided, that reset can fall inside the window. It looks like a jump of 490–2,150 units in one tick (31,000–138,000 u/s).

**Rule:** if a round reset (`round_state` event `round_start`) falls after the kill and inside the window, the window is **cut at the tick before the reset**. From the reset tick on, the killer's last state is held: aim changes and speed are 0, and firing is 0. The window keeps its length and its alignment on the kill.

- **38 windows** were cut this way.
- Since the killer only needs continuous data up to the cut, windows where the killer got a new character at the reset are kept rather than dropped.

## 7. Kept on purpose

- **Nuke ladder snap:** at one spot on Nuke, the engine snaps a player about 17–21 units sideways onto a ladder (x jumps to exactly 439.2). They then descend at about 200 u/s, which is ladder speed. This produces one tick at 1,116–1,371 u/s in 5 windows from 5 matches. It's real movement, so these windows are kept.
- **Weapons:** grenade, molotov and knife kills are kept. The weapon is stored with each window, so they can be filtered out later without re-processing.

## 8. Dropped kills

Kills from eligible folders (including duplicate copies), counted by `ingest/extract_windows.py`:

| Outcome | Kills | Meaning |
|---|---|---|
| **window kept** | **144,649** | |
| attacker_gap | 7,406 | the killer is missing at least one tick between 5 s before the kill and the end of the window (or the cut), e.g. the killer died within 1 s after the kill |
| world | 6,619 | no attacker slot: world damage, or a player kill whose attacker slot is missing in the data |
| victim_unknown | 1,907 | the victim's slot is missing |
| suicide | 924 | attacker = victim |
| teamkill | 807 | attacker and victim on the same team |
| team_unknown | 174 | a team code is missing, so a teamkill can't be ruled out |
| victim_gap | 0 | the victim is missing a tick in the 5 s before the kill |

- 25 eligible folders end up with no windows at all.
- Missing slots are concentrated in about 363 matches. In those, roughly 7.1k of 52k kills are dropped as `world` or `victim_unknown`, so some players' sets of windows in those matches are incomplete.
- Filling small gaps instead of dropping the window was rejected: on the check matches, gap drops were only 1–3%.

## 9. Train / validation / test split

- **Unit:** the split is by distinct match, after removing duplicates. All windows of a match go to the same split.
- **Fractions:** 70 / 15 / 15, random with seed 0. Only matches with at least one window are included.
- **Built once** by `data/split.py` and stored as `data/split_manifest.json`. The script refuses to overwrite an existing manifest.
- **Checks:** no match ID and no `match_date` appears in two splits, and no dropped duplicate copy appears in any split.

| Split | Matches | Windows | Avg rank > 0: q25 / median / q75 | Avg rank = 0 (unknown) |
|---|---|---|---|---|
| train | 679 | 86,481 | 5,019 / 7,345 / 10,042 | 243 |
| val | 146 | 18,315 | 4,503 / 7,466 / 10,118 | 50 |
| test | 145 | 18,810 | 4,565 / 7,313 / 11,305 | 52 |

| Map | train | val | test |
|---|---|---|---|
| Ancient | 69 | 13 | 14 |
| Anubis | 48 | 6 | 9 |
| Dust2 | 66 | 9 | 11 |
| Inferno | 128 | 40 | 27 |
| Mirage | 158 | 41 | 37 |
| Nuke | 70 | 11 | 9 |
| Overpass | 54 | 12 | 17 |
| Vertigo | 86 | 14 | 21 |

Totals: 994 distinct eligible matches, 970 with windows, 123,606 windows.

**Limitation:** the same person can play in a train match and a test match, and there's no way to detect it because the dataset has no player identity across matches.

### Standardisation (done at training time)
Each channel is rescaled to mean 0 and standard deviation 1. The mean and standard deviation are computed over **all training windows and ticks only**, then applied unchanged to validation and test. Each run saves them as `norm_stats.json`.

## 10. History and mistakes

- **Window length:** the first version used 3 s windows (2.5 s before + 0.5 s after; `windows/kill_v1/`). They were replaced by 5 s + 1 s.
- **Leaky first split:** the first split assigned folders, not distinct matches. 59 duplicate groups straddled the split: 30 val and 31 test matches had an identical copy in train. The first 30-minute training run (`runs/20261120-153127_cnn_ae`) used that split, so its validation numbers are **invalid**. Its timing is still valid.
- **Orphaned shards:** a rolled-back change once left shards on disk made by code no longer in the repository (`windows/kill_5s1s_orphan_teleport_run/`, unused). The current shards were re-made from the current code.

## 11. Output format and how to reproduce

- **Shards:** one Parquet file per match folder in `Scraper/kaggle/50GigDataset/windows/kill_5s1s/<match_id>.parquet`.
  - Metadata columns: `match_id, map, avg_rank, round, kill_tick, attacker, victim, weapon, headshot`.
  - `x` is a list of 384 × 9 float32 values, row by row (tick, channel).
- **Reproduce** (from the repository root):

```powershell
.\.venv\Scripts\python.exe -m ingest.extract_windows --config configs\extract.yaml
```

```powershell
.\.venv\Scripts\python.exe -m data.split --config configs\extract.yaml
```

Extraction takes about 2.5 minutes on all 1,215 folders. The split command only runs if `data/split_manifest.json` doesn't exist yet.

## Sources

| Numbers | Source |
|---|---|
| Kept / dropped kills, cut windows, ineligible folders | `windows/kill_5s1s/extract.log`, run finished 2026-11-20 16:43:38 |
| Ineligible folders by player count | `windows/kill_v1/extract.log` (same eligibility rule) |
| Split, rank and map tables | `data.split` output, 2026-11-20; `data/split_manifest.json` |
| Duplicate verification | one-off check scripts over all 109 groups, 2026-11-20 |
| Builds, dates, maps of all folders | `header` tables of all 1,215 folders |
| Convention check, gap-drop rate | one-match extraction check on 3 matches (3 s windows), 2026-11-20 |
| Null-slot concentration | first extraction pass (3 s windows) |
