# Duplicate matches leaked across the split (2026-11-20)

- **What:** the 1,215 CSDS match folders hold 1,041 distinct matches. 283 folders in 109 groups are copies of each other under different UUIDs (often dated folders 12/10 vs 12/11). The first split assigned by folder ID, so 59 groups straddled splits: 30 val and 31 test matches had a copy in train.
- **Impact:** run `20261120-153127_cnn_ae` (30-min first run, 3 s windows): val numbers invalid. Its timing results stand (604 epochs in 30:00).
- **How found:** while diagnosing that run's val swings, the worst window in train and in val had identical values to the unit (a round-reset jump).

## Copies verified identical (all 109 groups)
| Table(s) | Result |
|---|---|
| 25 of 31 files, incl. every event table (`player_death`, `weapon_fire`, `round_state`, …) | byte-identical |
| `header` | byte-identical in 108; 1 differs only in `providence` (`user` vs `auto`) |
| `player_vector`, `player_status`, `player_info` | identical in every column after sorting rows; only row order and pandas' stored row index (`__index_level_0__`) differ |
| `player_personal` | as above, plus the redacted `steam_id` letters are assigned in a different order |
| `csds` | bookkeeping only: own UUID, parse-job id, parse time, storage paths |

- Sort keys (`tick`/`round`, `player_id_fixed`, `player_id`) are unique per row in all 283 folders.
- `demo_id` and `sharecode` are "redacted" everywhere, so unusable as keys; `match_date` is unique per real match and agrees with the death-tick fingerprint in every group.

## Fix
- `data/split.py` dedups by `match_date` before splitting and checks that every copy gives identical windows. See `Decisions/split-match-disjoint.md`.
- Old manifest deleted and rebuilt.

## Rule
- Disjoint IDs are not disjoint matches. Before trusting any ID-based split, look for duplicate content (e.g. hash of the event tables).
