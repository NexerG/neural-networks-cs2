# Kill windows (2026-11-20)

- **Anchor:** kill tick from `player_death`. **Killer view only** (test 1).
  - Victim view (victim's aim toward their killer) = test 2. Victim has no rows after death, so it needs its own alignment.
  - First-visibility windows deferred: need per-player line-of-sight ray-casting; `is_spotted` is team-level.
- **Span (current, `kill_5s1s`):** 320 ticks before + 64 after = 384 ticks (5 s + 1 s at 64 tick); kill tick at index 320. 3 extra lead ticks feed the differences, then dropped. Set by the user, matching the CS:GO Kaggle set's 5 s + 1 s.
  - Superseded: 160 + 32 = 192 ticks (`kill_v1`), used only by run `20261120-153127_cnn_ae`.
- **Eligible match:** 10 distinct players and tick_rate 64 (drops Wingman).

## Channels (window, 9), float32
| # | Name | Definition | Unit |
|---|---|---|---|
| 0 | d_yaw | yaw[t] − yaw[t−1], wrapped to [−180, 180) | deg/tick |
| 1 | d_pitch | −(phi[t] − phi[t−1]) = elevation delta | deg/tick |
| 2 | ang_speed | hypot(d_yaw, d_pitch) | deg/tick |
| 3 | ang_accel | Δ ang_speed | deg/tick² |
| 4 | ang_jerk | Δ ang_accel | deg/tick³ |
| 5 | xhair_err | angle between killer view vector and killer-eye→victim-eye | deg |
| 6 | d_xhair_err | Δ xhair_err | deg/tick |
| 7 | firing | 1 on ticks with a killer `weapon_fire` event (any weapon) | 0/1 |
| 8 | speed_2d | hypot(Δx, Δy) × 64 | units/s |

- Eye = origin z + 64.06 − duck_amount × (64.06 − 46.04).
- Victim eye held at its last row (kill − 1) for ticks ≥ kill; victim rows at/after the kill tick are not used.
- Convention check (one-match check, 3 matches): median xhair_err at the kill tick 2–3°; max speed_2d ≈ 250.

## Round-reset cut (set by the user)
- At a round reset every living player is moved to spawn in one tick (31k–138k u/s jumps). Kills in the post-round seconds can have a reset inside the window.
- Rule: if a `round_state` `round_start` tick r falls after the kill and inside the window, the killer's rows are used up to r − 1 and the killer's last state is held for ticks ≥ r (deltas, speed 0); firing set to 0 from r on. Window keeps its length and alignment.
- Counted as `restart_cut` in `extract.log` (not a drop). Contiguity is required only up to the cut, so windows whose killer got a new pawn at the reset are kept.
- Rejected: dropping these windows; a blanket speed_2d > 1000 u/s cut.

## Kept on purpose
- Nuke ladder snap: x jumps ~457 → exactly 439.2 at y ≈ −1452, then z falls at ~200 u/s (ladder speed). 1,116–1,371 u/s for one tick, 5 windows in 5 matches. Real movement.
- Weapon: grenade, molotov and knife kills. `weapon` column is stored, so filtering at load needs no re-extraction.

## Drop rules (counted per reason in `extract.log`)
- world: `attacker_id_fixed` null. Covers world damage **and** player kills whose attacker slot is missing.
- victim_unknown: `player_id_fixed` (victim) null. Raw `player_id` could recover ~38% of these; rejected as an unverified assumption about raw-id semantics.
- team_unknown: either team code null; teamkill can't be decided.
- suicide, teamkill.
- attacker_gap: any killer tick missing in [kill − 323, cut). Includes the killer dying < 1 s after the kill.
- victim_gap: any victim tick missing in [kill − 323, kill).
- nonfinite.
- Rejected: forward-filling gaps. Gap drops were 1–3% on the check matches (3 s windows).
- Null slots cluster in ~363 matches (first pass crashed on them). There, world + victim_unknown ≈ 7.1k of 52k deaths, so some player-match bags are missing kills or deaths.

## Extraction result (`kill_5s1s`, 2026-11-20 16:43, `extract.log`)
- 1,215 match dirs → 1,162 shards (53 ineligible: 49 nine-player, 4 others), 0 failed; 25 shards have 0 windows.
- 144,649 windows; drops attacker_gap 7,406, world 6,619, victim_unknown 1,907, suicide 924, teamkill 807, team_unknown 174; restart_cut 38.
- All windows finite; max speed_2d 1,371 u/s (Nuke ladder).
- Dataset holds duplicate matches; dedup happens at the split (see `split-match-disjoint.md`).

## Shard format
- One Parquet file per match, `<match_id>.parquet`; meta columns `match_id, map, avg_rank, round, kill_tick, attacker, victim, weapon, headshot`.
- `x` = fixed_size_list<float32>[384 × 9], row-major (window, channel).
- `avg_rank` = mean of T and CT starters' avg rank; 0 = unknown.
