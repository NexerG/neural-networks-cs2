# Split: match-disjoint, deduplicated (2026-11-20)

- 70/15/15 train/val/test over **distinct matches**, `SEED = 0`, from shards with ≥ 1 window. `holdout/` not used.
- **Dedup first:** CSDS holds the same match under several folder UUIDs. `data/split.py` groups shards by the raw header's `match_date`, keeps the lowest match ID per group, lists the rest in the manifest's `duplicates_dropped`, and stops unless every copy gives identical windows (all columns except `match_id`). Asserts no `match_date` in two splits.
  - `demo_id` and `sharecode` are "redacted" in every match; `match_date` has one value per real match.
  - Copies verified identical in content: see `Mistakes/duplicate-matches-leak.md`.
  - Rejected: keeping all copies with each group forced into one split (copies would weight those matches 2–5× in training).
- Built once; `split.py` refuses to overwrite `data/split_manifest.json`. Committed.
- **Player-disjoint is not possible on CSDS:** `player_id_fixed` is a per-match slot, SteamIDs are redacted. The same person can appear in train and test through different matches. Stated as a limitation in the report; deviates from CLAUDE.md §14 by necessity.
- Standardisation: per-channel mean/std over all train windows and ticks, applied to val/test; saved per run as `norm_stats.json`.
- Split printout reports maps and rank quartiles (rank > 0) per split.

## Current manifest (rebuilt 2026-11-20, from `kill_5s1s`)
| Split | Matches | Windows |
|---|---|---|
| train | 679 | 86,481 |
| val | 146 | 18,315 |
| test | 145 | 18,810 |

- 994 distinct eligible matches, 168 duplicate copies dropped, 970 with windows.
- Superseded: the first manifest (built from `kill_v1`, no dedup) leaked; deleted.
