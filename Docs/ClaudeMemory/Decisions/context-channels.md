# Context channels for the Transformer autoencoder (2026-12-06)

- **Purpose (user):** more data in, same data out. The Transformer autoencoder takes 9 + 8 = 17 channels and reconstructs only the 9 `CHANNELS`; loss and anomaly score stay the squared error on those 9, so the run compares with `tf_base`.
- **Asked for (user):** hearing distance, killing through a wall, reaction time (time to shoot from the enemy entering the view), all from the killer's POV; then aim error, killer flashed, kill through smoke, spread when shooting.
- **Distances looked up, not guessed (user):** community guides gave 800–1,100 units / 8–28 m with no sources; values below come from CS2's own files.

## Looked-up values (CS2 game files via SteamTracking/GameTracking-CS2)
| Value | Used as | Source |
|---|---|---|
| Footstep and landing volume curve reaches 0 at 1,100 units (147 of 155 events) | `HEAR_STEP` | `soundevents/game_sounds_footsteps.vsndevts`; same in the 2023-12-14 version (earliest tracked) and the current one |
| Footstep sound played at origin + 20 units (`position_offset`) | `STEP_SOUND_Z` | same file |
| Silenced shots (M4A1-S, USP-S, MP5) reach 0 at 1,400 units | `HEAR_SILENCED` | `game_sounds_weapons.vsndevts`, current version only |
| Unsilenced shots still ~0.1 volume at 2,869 units (last curve point) | always heard | same file |
| `footstep_audible_threshold 0.55`, no description | `STEP_SPEED` = 0.55 × 250 = 137.5 u/s | `DumpSource2/convars.txt`; dump history starts Oct 2024 |
| `default_fov 90` (cheat-protected), 4:3 horizontal, Hor+ | 16:9 screen: tan(h/2) = 4/3 (106.26°), tan(v/2) = 0.75 (73.74°) | convar dump; Valve wiki "Fov" |

- Reading 0.55 as a fraction of 250 u/s is an interpretation. Measured: 98.7% of 3,039 recorded CS2CD footsteps (6 no-cheater matches) are at ≥ 137.5 u/s; 1% below 110 u/s.
- Recorded `player_footstep` events are ~1/15 of what running would produce (0.0033 events per tick above 130 u/s), so hearing is computed from speed, not from the event table.
- `sv_max_distance_transmit_footsteps 1250`: the server does not send steps beyond it; not used (the sound is silent past 1,100).

## Channels (`CONTEXT_CHANNELS`, appended after `CHANNELS`)
| # | Name | Definition |
|---|---|---|
| 9 | `vic_in_view` | victim spotted on the radar (`is_spotted` / `spotted`, team-level) **and** victim eye on the killer's 16:9 screen, in front; 0 from the kill tick |
| 10 | `vic_view_s` | seconds since `vic_in_view` last turned 1 (0 on the turning tick); 0 while off. Counts from the window start if already 1 there |
| 11 | `vic_steps_heard` | victim 2D speed ≥ 137.5 u/s and killer eye within 1,100 units of victim origin + 20; 0 from the kill tick |
| 12 | `vic_shot_heard` | 0 until the victim's first heard shot in the window, then 1 to the window end. Unsilenced always heard; silenced (flag, or `mp5sd` in the name) within 1,400 units (same distance as steps) |
| 13 | `wall_kill` | killing shot penetrated ≥ 1 surface (`penetration_amount` / `penetrated`); every tick |
| 14 | `smoke_kill` | `is_through_smoke` / `thrusmoke`; every tick |
| 15 | `att_flashed` | 1 from each `player_blind` tick on the killer for `ceil(blind_duration × 64)` ticks; 0 after a round-reset cut |
| 16 | `shot_spread` | killer's weapon accuracy penalty (`inaccuracy` / `accuracy_penalty`) on its shot ticks, 0 elsewhere |

- Meta columns added: `penetrations` (count), `reaction_s` = from the start of the victim's last on-screen stretch before the kill to the killer's first shot in [start, kill tick]; NaN if that start is before the window (incl. 3 lead ticks), the victim was never on screen, or no shot.
- Spread columns are the same quantity in both sets: identical resting value per weapon (AK-47 0.0064, Glock 0.0056), not raised by running → movement inaccuracy is not in it (`speed_2d` carries movement).
- MP5-SD shots are flagged silenced in both sets already (1,632 CSDS, 627 CS2CD shots, 100%); the name rule changes nothing.
- All context channels standardised with train-only stats, as the 9 (binary ones too, like `firing`).

## Choices (user)
- Visibility: radar spotting ∧ on screen. Rejected: ray-casting against map geometry (new dependency awpy, today's map files not Dec 2023's, speed untested over ~89M ticks); on screen only.
- Screen: 16:9. Rejected: 4:3 (90°).
- Reaction time as the per-tick `vic_view_s`. Rejected: one value broadcast over the window + a "known" flag. `reaction_s` kept as a meta column.
- `vic_shot_heard` held to the window end ("hold it for the entire window"). Rejected: shot tick only; fixed 0.5 s / 1 s hold.
- Recoil aim error dropped. CSDS `x/y_aimpunch` hold one value between shots, start at 0 on the first shot and sit near 0/90/270 — not decodable to degrees. CS2CD measured: bullet direction = eye angles + 2 × `aim_punch_angle` on the same tick (median angle to `bullet_damage.damage_dir` 0.553° vs 0.923° with no punch, p90 2.50° vs 5.99°; 2,690 hits, 10 no-cheater matches), matching the community `weapon_recoil_scale` 2.

## Checks (2026-12-06)
- Extraction: CSDS 144,649 windows in 6:23, CS2CD 86,734 in 4:45; drop counts identical to `kill_5s1s`; 0 failed. Every shard: same meta and bit-identical first 9 channels.
- Constructed window (known onset, shot, flash, victim shot): every channel and `reaction_s` = 20/64 s as expected.

| Check | CSDS | CS2CD |
|---|---|---|
| `wall_kill` share (death table share) | 0.0286 (0.0278) | 0.1293 (0.1225) |
| `smoke_kill` share | 0.0440 | 0.0409 |
| `att_flashed` at kill tick vs death flag "attacker blind" | 0.0226 vs 0.0042; all flagged covered, 2,662 extra | 0.0222 vs 0.0151; all covered, 617 extra |
| `vic_in_view` at kill − 1 / ever before the kill | 0.8009 / 0.8734 | 0.6608 / 0.7401 |
| `reaction_s` defined; quantiles 10/50/90/max (s) | 0.8666; 0.031 / 0.188 / 0.703 / 5.0 | 0.7310; 0.031 / 0.188 / 0.766 / 5.0 |
| `shot_spread` median at shots, AK-47 / M4A1-S | 0.0210 / 0.0174 | 0.0190 / 0.0155 |
| Negative `vic_view_s`, spread off shot ticks | 0 / 0 | 0 / 0 |

- `att_flashed` spans the whole `blind_duration` incl. the fade; the game's kill flag is stricter (a subset). Kept as defined.
- CS2CD per-player spotting (27.8M window ticks): when the killer is in the victim's `approximate_spotted_by`, `vic_in_view` = 1 on 99.62% of ticks; when `vic_in_view` = 1, the killer is the spotter on 79.30% → ~21% of in-view ticks come from a teammate's spotting (the known cost of radar spotting over ray-casting). Not available on CSDS.
- `reaction_s` max 5.0 s = onset on the first window tick, shot on the kill tick (allowed; > 5 would be a bug).
- `tf_base` after the eval changes: CS2CD check 0.5531 / 0.2250, `cs2cd_check.jsonl` identical (95 values); `summarise_run` best val MSE 0.01671.
- Smoke (1 min, scratch config): train (86,481, 384, 17), val (18,315, 384, 17); 204,057 parameters; val MSE on the 9 channels 0.4865 → 0.4239 in 2 epochs (`tf_base` smoke 0.4976 → 0.4384); output (batch, 384, 9).
- Run (user, 2026-12-06): `configs/transformer/tf_ctx.yaml` on the VU MIF HPC (V100), 6 h budget or 30 min without improvement, or stopped by hand (`scancel`). Compared with `tf_base` as is (user), though that run was 2 h on the RTX 3080.

## Result (job 260242, `runs/20261206-161033_tf_ctx`)
| Run | Epochs | Stop | Best val MSE (epoch, min) | Best in first 2 h | CS2CD PR-AUC hand-checked / all | ROC-AUC hand-checked / all | Recall@1% FPR hand-checked |
|---|---|---|---|---|---|---|---|
| `tf_base` | 186 | 2 h budget | 0.01671 (170, 110.2) | 0.01671 | 0.5531 / 0.2250 | 0.5377 / 0.5158 | 0.0672 |
| `tf_ctx` | 447 | 30 min no improvement, 3:48:21 | 0.00988 (388, 198.2) | 0.01350 (234) | 0.5740 / 0.2414 | 0.5670 / 0.5517 | 0.0782 |

- All 9 rebuilt channels lower on `best.pt`; largest drops `firing` 0.00748 → 0.00198, `d_pitch` 0.04306 → 0.02304.
- Not separated: channels vs longer training vs V100 / CUDA 12.6. Per-channel contribution untested (no ablation in Stage 3 scope).
- Written up: `transformer_report.md` §2/§4/§5/§6, `training_runs_report.md` §7.

## Transformer fitted, context channels (job 260298, `runs/20261206-203901_tf_mil_ctx_ae_init`)
- User (2026-12-06): "fit it"; VU MIF HPC (`train/slurm_train_mil.sh`); simple baseline on all 17 channels; committed first (`6930086`); name "Transformer fitted, context channels".
- `configs/mil/tf_mil_ctx_ae_init.yaml`: as `tf_mil_ae_init`, 17 in, encoder + norm stats from `tf_ctx`; 28 encoder tensors copied, 0 skipped; 105,538 params.

| Model | Val PR-AUC (epoch) | Test PR-AUC hand-checked (95% CI) | Test PR-AUC all (95% CI) | Recall@1% FPR hand-checked / all |
|---|---|---|---|---|
| Transformer fitted (9 ch) | 0.7566 (16) | 0.9019 (0.849–0.940) | 0.7118 (0.584–0.824) | 0.4309 / 0.3085 |
| Transformer fitted, context channels | 0.7332 (13) | 0.9306 (0.882–0.963) | 0.7356 (0.606–0.863) | 0.5160 / 0.3883 |
| Simple baseline (9 ch) | | 0.8293 (0.757–0.893) | 0.6356 (0.513–0.749) | 0.1755 / 0.1223 |
| Simple baseline, 17 channels | | 0.9258 (0.877–0.960) | 0.7706 (0.653–0.863) | 0.5904 / 0.2926 |

- The 17-channel baseline ties / beats the neural model → the gain is in per-player averages of the new channels, not in the time course.
- Scratch check (not in a run folder, 2026-12-06): single per-player features on hand-checked test bags, ROC-AUC: mean `vic_in_view` 0.150 (low = cheater), mean `wall_kill` 0.812, mean `firing` 0.194. Read as wallhack behaviour, not label leakage, but CS2CD labels came from human demo review, which may favour exactly these cheaters. Not proven either way.
- Eval change checked: `mil_eval` / `mil_cutoffs` on the 9-channel `tf_mil_ae_init` reproduce its `test_eval.jsonl` / `test_cutoffs.jsonl` byte for byte.

## Code
- `extract_match(..., context)` in both extractors; `configs/extract_ctx.yaml`, `configs/extract_cs2cd_ctx.yaml` → `kill_5s1s_ctx/`. Old shards and configs unchanged.
- `TransformerAutoencoder(..., n_out)`; `train_ae.build_model` passes `model.n_out` (default = input count); loss, `evaluate`, `window_errors`, `val_errors` compare with the first `n_out` / 9 channels; `data.context` picks the 17-channel list; eval scripts take the channel count from the run's `norm_stats.json`.
- Not done: Supervised Transformer (random start) on the new channels; CNN / GRU autoencoders; other enemies' sounds; walls muffling sound.
