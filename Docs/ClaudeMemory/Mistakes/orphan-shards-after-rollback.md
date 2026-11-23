# Shards made by rolled-back code (2026-11-20)

- An attempt that was later rolled back added a `teleport` drop (speed_2d > 1000 u/s) to `ingest/extract_windows.py` and re-extracted `kill_5s1s`. The rollback restored the file but not the shards.
- Result: shards on disk dropped 9 windows that the code in the repo keeps. Found because `extract.log` listed a drop reason (`teleport`) the code doesn't have, and its start time didn't match any run in this session.
- A conclusion drawn from those shards ("0 windows span a round restart") was wrong; the clean shards have 4.
- Orphaned shards kept for reference at `windows/kill_5s1s_orphan_teleport_run/` (not used).
- Rule: after any rollback, compare `extract.log`'s drop reasons and start time against the code before trusting shards; re-extract if they disagree.
