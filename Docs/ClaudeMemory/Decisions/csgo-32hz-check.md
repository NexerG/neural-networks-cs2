# CS:GO labelled check, 32 Hz 8-channel format (2026-11-22)

- **Purpose:** score the labelled CS:GO Kaggle set (2,000 cheaters, 10,000 legit players, 30 kill windows each) with an autoencoder trained on CS2 only. CS:GO is scored, never fitted, so it has no split; the CS2 test split stays unused.
- **Chosen by the user over:** CS2CD (an exact format match, still the deferred labelled check) and upsampling CS:GO to 64 Hz with speed_2d zero-filled (rejected: the format itself would look anomalous).

## CS:GO source (inferred from data, Kaggle page not found)
- `(players, 30, 192, 5)` float32, 32 Hz, kill at index 160 (firing = 1 there in 100% of windows), 5 s + 1 s.
- Channels: Δyaw, Δpitch, crosshair-to-victim yaw offset, pitch offset, firing.
- Pitch is raw CS pitch (down positive): spray-time mean Δpitch +0.26 (legit), +0.22 (cheaters) vs −0.17 for CS2 elevation. Flipped at conversion; after the flip −0.26 / −0.23 vs −0.19 (CS2 val).
- No positions, no rank, no map, no player IDs. Labelling method unverified.

## Common format `(192, 8)`, `CHANNELS_32HZ`
- Same channels as `kill-windows-v1.md` minus speed_2d, in degrees per 32 Hz sample.
- CS2: sample i = ticks 2i and 2i + 1 of `kill_5s1s`. d_yaw, d_pitch = sum of the two tick deltas (yaw re-wrapped); xhair_err = tick 2i + 1; firing = max of the pair. The kill tick 320 lands in sample 160. Done at load (`cs2_to_32hz`), no re-extraction.
- CS:GO: xhair_err = min(hypot(yaw offset, pitch offset), 180); d_pitch = −Δpitch.
- Derived channels (speed, accel, jerk, d_xhair_err) come from one shared function, `channels_32hz`. Diffs take 0 at sample 0 (accel, d_xhair_err) and samples 0–1 (jerk), the same for both datasets.
- All CS2 kill types kept (user): grenade, fire and knife kills (1.7% of windows, no shot on the kill sample) only widen "normal"; CS:GO has none to mis-score.

## Measured checks
- hypot vs exact angle, 3 raw CS2 matches, 5 s before each kill (119,359 ticks): median |diff| 0.014°, p95 1.5°. Below 10°: p95 0.08°. 10–45°: p95 0.75°. Above 45°: median 0.29°, p95 9.1°.
- Median |value| per channel, CS:GO vs CS2 val: d_yaw 0.132 / 0.159, d_pitch 0.049 / 0.045, ang_speed 0.226 / 0.236, xhair_err 11.6 / 12.3.
- Median xhair_err at the kill differs (2.2° CS:GO, 3.2° CS2 at 64 Hz): the target point probably differs. Not removable.

## Evaluation (`eval/csgo_check.py`)
- Player score = mean window MSE over the player's 30 windows. Metrics at player level: PR-AUC, ROC-AUC, precision@100/500, recall at 1% FPR; a chance row (prevalence 0.167; random scores gave PR-AUC 0.1666).
- Domain-shift table: median window MSE on CS2 val, CS:GO legit, CS:GO cheaters. Anomaly here mixes "other game" with "cheater"; the meaningful comparison is cheaters vs legit within CS:GO.
- No skill bracket in CS:GO, so the good-player confounder can't be checked on it.
- Model: test-1 base settings (`configs/csgo/cnn_32hz.yaml`), 2 h.
