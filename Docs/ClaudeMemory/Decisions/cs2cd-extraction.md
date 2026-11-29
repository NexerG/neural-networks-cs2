# CS2CD labelled check, kill_5s1s windows (2026-11-22)

- **Purpose:** score the CSDS-trained test-1 autoencoders on CS2CD (CS2, 64 tick, per-player cheater labels) in exactly the `kill-windows-v1.md` format `(384, 9)`. CS2CD is scored, never fitted, so no split.
- **Source:** HF `CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection`, 795 matches (317 `with_cheater_present`, 478 `no_cheater_present`), demoparser2 output: one tick Parquet (222 columns, all 10 players every tick) + one event JSON per match. Stored at `Scraper/kaggle/CS2CD/` (49 GB, sizes verified against the HF listing).
- **Not CSDS:** 0 of 795 CS2CD matches share ≥ 80% of kills with any CSDS match (consecutive-kill fingerprint: tick gap, weapons, headshots). The same fingerprint finds all 283 known CSDS duplicate dirs. No CS2CD-internal duplicates. CS2CD has 15 maps, CSDS 8 (train, basalt, edin, office, thera, italy, mills are CS2CD-only).

## Labels
- `cheaters` list per JSON (`Player_N`), only in the 317 reviewed matches: 1,309 cheater player-matches, 1–10 per match (41% of players in those matches).
- Folder split = VAC ban seen on csstats.gg at scrape/download time (matches 2–32 days old): `with_cheater_present` = ≥ 1 VAC-banned player, `no_cheater_present` = none.
- `with_cheater_present`: "manually labelled and verified" (card). Who labelled the 317 and by what rule: in neither source. 1,309 cheaters ≈ 4 per match, more than bans alone (inference).
- `no_cheater_present`: not reviewed. Authors' sample of 50 no-ban matches, drawn from all 10,732 scraped (not the released 478): 14 of 500 players cheating "beyond a reasonable doubt" → "not cheater" precision 97.2%.
- Authors' sample of 50 VAC-ban matches: ban as cheater label precision 92.6%, recall 24.7%; unbanned players 55.6% clean (trust-factor matchmaking). Authors recommend "unknown" for unbanned players in these matches; the card says these files were hand-labelled instead.
- "Beyond a reasonable doubt" is stated only for the 100-match sample. An earlier version of this note said "unsure → not cheater": in neither source, removed 2026-11-29.
- Sources: HF card README warning block; Loo & Lužkov, "Counter-Strike 2 Game data collection with cheat labelling" (ITU Copenhagen, linked from the card), §4.1.4, §4.2, §5.1.1 Table 3, §7.
- `Player_N` is a per-match slot; no identity across matches.

## Conventions (measured on 20 cheater matches, 1,470 kills)
- `phi_ang = 90 + pitch` (elevation = −pitch): median xhair_err at kill − 1 is 2.12° vs 6.33° with the other sign (CSDS 2–3°). `theta_ang = yaw`. Eye formula unchanged.
- Round reset = `round_prestart` tick (teleport tick equals it in 77/77 resets; in CSDS `round_start` = `round_prestart`).
- Dead players have rows (21.5%): tracks use `is_alive` rows only, to match CSDS.
- Tick steps mostly 1, 190 gaps of 2–5 ticks: handled by the existing gap drops.
- 0/1,470 warmup kills; no warmup rule added. 10 distinct players in all 20.

## Extraction (`ingest/extract_cs2cd.py`)
- Same drop rules and order as CSDS. world = weapon `world` or empty attacker; teams = each player's `team_num` at kill − 1 (missing → team_unknown).
- `match_id` = `w<N>` / `n<N>`. Extra column `cheater` (killer listed). `round` = `total_rounds_played` + 1 at the kill.
- `avg_rank` = CS Rating for the 260 Premier matches; 0 for the 535 Official matches, whose rank is a skill-group name (user chose Premier-only rank; skill groups not stored). CSDS ranks are also CS Rating or 0 (64% / 36% of the 970 split matches).
- One-match check (w0, w1, w10): median xhair_err at the kill 1.0–1.8°, shot on the kill 98–100%, max speed_2d 288–349 u/s (above CSDS's ~250; probably air-strafing / bunny-hop, unverified).

## Extraction result (2026-11-22, `extract.log`)
- 795 matches → 794 shards (n3 has 9 players), 0 failed, 86,734 windows (17,797 cheater). Drops attacker_gap 3,842, world 3,243, teamkill 859, suicide 227, team_unknown 18, victim_unknown 9; restart_cut 25; victim_gap 0.
- 7,247 player-matches; 1,279 of 1,309 listed cheaters have ≥ 1 window. Median xhair_err at the kill 2.17° (CSDS val 2.76°). Max speed_2d 1,092 u/s, p99.9 352.
- Legit channel medians within ~10% of CSDS val. Zero pitch-change ticks: 48.1% legit, 56.4% cheaters, 48.5% CSDS val (cheaters' median |d_pitch| = 0 is not an artefact unique to them).
- Results: `reports/stage3/cs2cd_check_report.md`. Best detector `dil_1_32`, not `latent32` (best val MSE).

## Evaluation (`eval/cs2cd_check.py`)
- Window MSE on all 9 channels with each run's CSDS-train normalisation. Player-match score = mean window MSE of that killer in that match.
- Groups: *reviewed* (317 cheater matches only) and *all* (+ 478 unreviewed as legit). Metrics: PR-AUC, ROC-AUC, precision@100/500, recall at 1% FPR, chance row = prevalence.
- Flag = score above the 99th percentile of CSDS val player-match scores.
- Rank: Premier matches only, terciles of match CS Rating.
- Prevalence is far above real matchmaking (cheaters cluster through trust factor), so precision here is optimistic for deployment.
