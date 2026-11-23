# CS2CD check: test-1 autoencoders on labelled CS2 matches

**Status:** done, all 8 test-1 runs scored · **Script:** `python -m eval.cs2cd_check --windows Scraper/kaggle/CS2CD/windows/kill_5s1s runs/<id> ...` · **Results:** `runs/<id>/cs2cd_check.jsonl` · **Date:** 2026-11-22 · **Commit:** none (the project isn't a git repository yet)

## Purpose

Test 1 measured how well each autoencoder rebuilds normal killer aim. This check asks whether that reconstruction error picks out cheaters. The models were trained on CSDS only and never see CS2CD. CS2CD is only scored, so it needs no split.

## Data

| | |
|---|---|
| Source | CS2CD (Hugging Face `CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection`): 795 CS2 matches, 64 tick, parsed with demoparser2 |
| Overlap with CSDS | none: 0 of 795 matches share ≥ 80% of their kills with any CSDS match |
| Labels | per player per match. In the 317 matches with a cheater, every player was reviewed by hand (conservative: unsure → not cheater). The 478 matches without a cheater were not reviewed |
| Windows | the same as CSDS: killer view, 5 s before + 1 s after the kill, `(384, 9)`, same channels and drop rules. Conventions in `docs/ClaudeMemory/Decisions/cs2cd-extraction.md` |
| Extraction | 795 matches → 794 shards (1 has 9 players), 0 failed, **86,734 windows** (17,797 cheater, 68,937 legit). Drops: attacker_gap 3,842, world 3,243, teamkill 859, suicide 227, team_unknown 18, victim_unknown 9; restart_cut 25 |
| Player-matches | 7,247 with ≥ 1 kill window. 1,279 cheaters (of the 1,309 listed, 30 have no kill window) |

### Data checks

| Check | CS2CD | CSDS val |
|---|---|---|
| Median crosshair error at the kill | 2.17° | 2.76° |
| Shot on the kill sample | 98.7% | – |
| All windows finite | yes | yes |
| Max speed_2d (99.9th percentile) | 1,092 (352) u/s | 388 u/s (max) |

| Channel, median \|value\| | CS2CD legit | CS2CD cheaters | CSDS val |
|---|---|---|---|
| d_yaw | 0.0724 | 0.0467 | 0.0663 |
| d_pitch | 0.0165 | 0.0000 | 0.0154 |
| ang_speed | 0.1102 | 0.0697 | 0.1078 |
| ang_accel | 0.0491 | 0.0361 | 0.0520 |
| ang_jerk | 0.0728 | 0.0562 | 0.0773 |
| xhair_err | 12.18 | 10.75 | 12.34 |
| d_xhair_err | 0.1464 | 0.1260 | 0.1423 |
| speed_2d | 111.8 | 147.1 | 105.8 |

- **CS2CD legit players look like CSDS.** Every channel median is within about 10%.
- **Ticks with no pitch change are common in both datasets:** 48.1% for CS2CD legit, 48.5% for CSDS val, 56.4% for CS2CD cheaters. The cheaters' median of 0.0000 means more than half of their ticks have no pitch change. It isn't a value that only cheaters have.
- **Cheaters move their aim less per tick and run faster.** Their median speed_2d is 147 against 112 for legit players.

## Method

| | |
|---|---|
| Score | per-window MSE on all 9 channels, scaled with each run's CSDS-train statistics. Player-match score = mean over that killer's windows in that match |
| Groups | *reviewed*: the 317 cheater matches only (2,686 player-matches, 47.6% cheaters). *all*: plus the 478 unreviewed matches as legit (7,247 player-matches, 17.6% cheaters) |
| Metrics | PR-AUC, ROC-AUC, precision@100 / @500, recall at 1% FPR. *Chance* = what a random ranking scores |
| Flag | player-match score above the 99th percentile of CSDS val player-match scores |
| Rank | Premier matches only (CS Rating), split into terciles of the match rating. Official matches have skill-group names and are left out of this table |

## Results

### Player-match ranking

| Run | Group | PR-AUC | ROC-AUC | Precision@100 | Precision@500 | Recall at 1% FPR |
|---|---|---|---|---|---|---|
| chance | reviewed | 0.4762 | 0.5000 | 0.4762 | 0.4762 | 0.0100 |
| `20261120-174513_base` | reviewed | 0.6576 | 0.6453 | 0.9000 | 0.7500 | 0.0782 |
| `20261120-194845_width32` | reviewed | 0.6743 | 0.6530 | 0.9200 | 0.7740 | 0.1063 |
| `20261121-134031_width128` | reviewed | 0.6045 | 0.5976 | 0.9000 | 0.6460 | 0.0751 |
| `20261121-154536_latent8` | reviewed | 0.5671 | 0.5761 | 0.7700 | 0.5800 | 0.0547 |
| `20261121-192648_latent32` | reviewed | 0.6533 | 0.6330 | 0.9600 | 0.7280 | 0.1032 |
| `20261121-215530_dil_1_2` | reviewed | 0.6043 | 0.5958 | 0.9000 | 0.6640 | 0.0790 |
| `20261122-095255_dil_1_32` | reviewed | 0.6816 | 0.6636 | 0.9200 | 0.7660 | 0.1087 |
| `20261122-121755_lr3e-4` | reviewed | 0.6046 | 0.5929 | 0.8900 | 0.6720 | 0.0711 |
| chance | all | 0.1765 | 0.5000 | 0.1765 | 0.1765 | 0.0100 |
| `20261120-174513_base` | all | 0.3036 | 0.6121 | 0.6100 | 0.4460 | 0.0594 |
| `20261120-194845_width32` | all | 0.3241 | 0.6202 | 0.5900 | 0.4960 | 0.0657 |
| `20261121-134031_width128` | all | 0.2530 | 0.5586 | 0.6400 | 0.3500 | 0.0625 |
| `20261121-154536_latent8` | all | 0.2239 | 0.5330 | 0.5400 | 0.2680 | 0.0430 |
| `20261121-192648_latent32` | all | 0.3006 | 0.5993 | 0.6700 | 0.4560 | 0.0727 |
| `20261121-215530_dil_1_2` | all | 0.2537 | 0.5576 | 0.6200 | 0.3420 | 0.0586 |
| `20261122-095255_dil_1_32` | all | 0.3296 | 0.6317 | 0.6100 | 0.4920 | 0.0688 |
| `20261122-121755_lr3e-4` | all | 0.2580 | 0.5571 | 0.6200 | 0.3700 | 0.0657 |

### Flagged above the CSDS val 99th percentile

| Run | Threshold | CSDS val | Cheaters | Legit, reviewed | Legit, all |
|---|---|---|---|---|---|
| `20261120-174513_base` | 0.01325 | 1.0% | 7.6% | 0.9% | 1.5% |
| `20261120-194845_width32` | 0.01793 | 1.0% | 8.6% | 0.7% | 1.4% |
| `20261121-134031_width128` | 0.01214 | 1.0% | 7.0% | 0.5% | 1.4% |
| `20261121-154536_latent8` | 0.11340 | 1.0% | 5.3% | 0.6% | 1.4% |
| `20261121-192648_latent32` | 0.00410 | 1.0% | 10.1% | 1.0% | 1.8% |
| `20261121-215530_dil_1_2` | 0.01079 | 1.0% | 7.0% | 0.7% | 1.5% |
| `20261122-095255_dil_1_32` | 0.01078 | 1.0% | 10.3% | 0.9% | 1.8% |
| `20261122-121755_lr3e-4` | 0.01323 | 1.0% | 7.0% | 0.8% | 1.3% |

### Median window MSE

| Run | CSDS val | CS2CD legit | CS2CD cheaters |
|---|---|---|---|
| `20261120-174513_base` | 0.00112 | 0.00113 | 0.00146 |
| `20261120-194845_width32` | 0.00130 | 0.00131 | 0.00167 |
| `20261121-134031_width128` | 0.00093 | 0.00092 | 0.00104 |
| `20261121-154536_latent8` | 0.01260 | 0.01212 | 0.01362 |
| `20261121-192648_latent32` | 0.00026 | 0.00026 | 0.00031 |
| `20261121-215530_dil_1_2` | 0.00082 | 0.00082 | 0.00092 |
| `20261122-095255_dil_1_32` | 0.00102 | 0.00103 | 0.00130 |
| `20261122-121755_lr3e-4` | 0.00078 | 0.00078 | 0.00088 |

### Premier matches by CS Rating tercile

The rating bands differ by group, because the terciles are computed over each group's matches.

| Run | Group | CS Rating | Player-matches | Cheaters | Chance PR-AUC | PR-AUC | ROC-AUC | Flagged cheaters | Flagged legit |
|---|---|---|---|---|---|---|---|---|---|
| `20261120-174513_base` | reviewed | 3436-14484 | 392 | 113 | 0.2883 | 0.4690 | 0.6079 | 4.4% | 0.0% |
| | reviewed | 14484-17635 | 316 | 196 | 0.6203 | 0.7853 | 0.6763 | 8.7% | 0.0% |
| | reviewed | 17635-24856 | 329 | 233 | 0.7082 | 0.8294 | 0.6812 | 6.4% | 1.0% |
| | all | 3161-10299 | 839 | 32 | 0.0381 | 0.0437 | 0.5419 | 0.0% | 0.5% |
| | all | 10299-15682 | 800 | 123 | 0.1537 | 0.3203 | 0.6179 | 6.5% | 1.0% |
| | all | 15682-24856 | 704 | 387 | 0.5497 | 0.7248 | 0.6748 | 7.5% | 1.3% |
| `20261120-194845_width32` | reviewed | 3436-14484 | 392 | 113 | 0.2883 | 0.4588 | 0.6043 | 4.4% | 0.0% |
| | reviewed | 14484-17635 | 316 | 196 | 0.6203 | 0.8019 | 0.6932 | 7.1% | 0.0% |
| | reviewed | 17635-24856 | 329 | 233 | 0.7082 | 0.8346 | 0.6936 | 6.9% | 3.1% |
| | all | 3161-10299 | 839 | 32 | 0.0381 | 0.0469 | 0.5373 | 0.0% | 0.5% |
| | all | 10299-15682 | 800 | 123 | 0.1537 | 0.3534 | 0.6267 | 6.5% | 0.6% |
| | all | 15682-24856 | 704 | 387 | 0.5497 | 0.7440 | 0.6903 | 7.0% | 1.9% |
| `20261121-134031_width128` | reviewed | 3436-14484 | 392 | 113 | 0.2883 | 0.4170 | 0.5768 | 4.4% | 0.0% |
| | reviewed | 14484-17635 | 316 | 196 | 0.6203 | 0.7508 | 0.6345 | 7.7% | 0.0% |
| | reviewed | 17635-24856 | 329 | 233 | 0.7082 | 0.7914 | 0.6202 | 6.4% | 1.0% |
| | all | 3161-10299 | 839 | 32 | 0.0381 | 0.0368 | 0.4971 | 0.0% | 0.7% |
| | all | 10299-15682 | 800 | 123 | 0.1537 | 0.2796 | 0.5709 | 6.5% | 0.3% |
| | all | 15682-24856 | 704 | 387 | 0.5497 | 0.6740 | 0.6174 | 7.0% | 1.3% |
| `20261121-154536_latent8` | reviewed | 3436-14484 | 392 | 113 | 0.2883 | 0.3610 | 0.5653 | 3.5% | 0.7% |
| | reviewed | 14484-17635 | 316 | 196 | 0.6203 | 0.7243 | 0.6227 | 6.1% | 0.0% |
| | reviewed | 17635-24856 | 329 | 233 | 0.7082 | 0.7732 | 0.6115 | 6.0% | 1.0% |
| | all | 3161-10299 | 839 | 32 | 0.0381 | 0.0429 | 0.5594 | 0.0% | 1.0% |
| | all | 10299-15682 | 800 | 123 | 0.1537 | 0.2155 | 0.5391 | 4.9% | 0.9% |
| | all | 15682-24856 | 704 | 387 | 0.5497 | 0.6555 | 0.6106 | 6.2% | 0.9% |
| `20261121-192648_latent32` | reviewed | 3436-14484 | 392 | 113 | 0.2883 | 0.4527 | 0.5930 | 9.7% | 0.0% |
| | reviewed | 14484-17635 | 316 | 196 | 0.6203 | 0.7796 | 0.6656 | 12.2% | 0.8% |
| | reviewed | 17635-24856 | 329 | 233 | 0.7082 | 0.8144 | 0.6533 | 9.4% | 2.1% |
| | all | 3161-10299 | 839 | 32 | 0.0381 | 0.0428 | 0.5447 | 0.0% | 0.9% |
| | all | 10299-15682 | 800 | 123 | 0.1537 | 0.3210 | 0.5870 | 13.0% | 1.2% |
| | all | 15682-24856 | 704 | 387 | 0.5497 | 0.7086 | 0.6528 | 10.6% | 1.9% |
| `20261121-215530_dil_1_2` | reviewed | 3436-14484 | 392 | 113 | 0.2883 | 0.4327 | 0.5812 | 4.4% | 0.0% |
| | reviewed | 14484-17635 | 316 | 196 | 0.6203 | 0.7454 | 0.6216 | 8.7% | 0.0% |
| | reviewed | 17635-24856 | 329 | 233 | 0.7082 | 0.7856 | 0.6084 | 6.4% | 1.0% |
| | all | 3161-10299 | 839 | 32 | 0.0381 | 0.0393 | 0.5165 | 0.0% | 0.4% |
| | all | 10299-15682 | 800 | 123 | 0.1537 | 0.2756 | 0.5634 | 6.5% | 0.9% |
| | all | 15682-24856 | 704 | 387 | 0.5497 | 0.6737 | 0.6127 | 7.5% | 1.3% |
| `20261122-095255_dil_1_32` | reviewed | 3436-14484 | 392 | 113 | 0.2883 | 0.4828 | 0.6060 | 6.2% | 0.0% |
| | reviewed | 14484-17635 | 316 | 196 | 0.6203 | 0.8124 | 0.6998 | 13.8% | 0.8% |
| | reviewed | 17635-24856 | 329 | 233 | 0.7082 | 0.8463 | 0.7054 | 8.6% | 1.0% |
| | all | 3161-10299 | 839 | 32 | 0.0381 | 0.0464 | 0.5228 | 0.0% | 0.7% |
| | all | 10299-15682 | 800 | 123 | 0.1537 | 0.3585 | 0.6307 | 10.6% | 0.9% |
| | all | 15682-24856 | 704 | 387 | 0.5497 | 0.7610 | 0.7063 | 10.6% | 1.3% |
| `20261122-121755_lr3e-4` | reviewed | 3436-14484 | 392 | 113 | 0.2883 | 0.4365 | 0.5827 | 6.2% | 0.4% |
| | reviewed | 14484-17635 | 316 | 196 | 0.6203 | 0.7327 | 0.6040 | 8.7% | 0.8% |
| | reviewed | 17635-24856 | 329 | 233 | 0.7082 | 0.7914 | 0.6100 | 6.9% | 1.0% |
| | all | 3161-10299 | 839 | 32 | 0.0381 | 0.0401 | 0.5057 | 0.0% | 0.4% |
| | all | 10299-15682 | 800 | 123 | 0.1537 | 0.2842 | 0.5661 | 8.1% | 0.9% |
| | all | 15682-24856 | 704 | 387 | 0.5497 | 0.6665 | 0.6020 | 7.8% | 1.3% |

## Reading the results

- **Every run ranks cheaters above chance.** The best, `dil_1_32`, reaches ROC-AUC 0.66 on *reviewed* (PR-AUC 0.68 vs chance 0.48) and 0.63 on *all* (0.33 vs 0.18). The weakest, `latent8`, reaches 0.58 and 0.53.
- **Only the most extreme scores are reliable.** Precision among the top 100 is 0.77–0.96 on *reviewed*. At a threshold that flags 1% of CSDS val, 5–10% of cheaters and 0.5–1.8% of legit players are flagged.
- **A lower test-1 val MSE doesn't mean a better detector.** `latent32` rebuilt CSDS val best but ranks fourth here. `dil_1_32` and `width32` detect best.
- **The signal holds within skill bands.** ROC-AUC is 0.57–0.71 in every *reviewed* tercile, and 0.54–0.71 in the middle and top *all* terciles. Only the lowest *all* tercile, with 32 cheaters, sits near chance (0.50–0.56).
- **Cheaters cluster at high ratings.** The top tercile is 55–71% cheaters. Rating and label are strongly linked, so the overall numbers mix skill with cheating; the within-tercile rows are the cleaner evidence.

## Caveats

- **Prevalence is far above real matchmaking:** 47.6% cheaters (*reviewed*) and 17.6% (*all*). Precision would be much lower in real play.
- **The *all* group's legit labels are unreviewed.** The authors estimate 97.2% of those players are clean, so a few percent of "legit" are probably cheaters. The *all* numbers are pessimistic for that reason.
- **Some cheaters are labelled legit.** Labelling was conservative, so some cheaters in the 317 reviewed matches are probably marked legit.
- **No skill bracket for 535 matches.** Official matches use skill-group names, and the user chose to leave them out of the rank table.
- **One seed, one training run per variant.** The spread between seeds is unknown.
