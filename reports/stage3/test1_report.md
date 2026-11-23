# Test 1: CNN autoencoder variants, 2 h each

**Status:** all 8 variants done (base, width32, width128, latent8, latent32, dil_1_2, dil_1_32, lr3e-4) · **Configs:** `configs/test1/*.yaml` · **Seed:** 0 · **Dates:** 2026-11-20 to 2026-11-22 · **Commit:** none (the project isn't a git repository yet)

## Purpose

Test 1 changes one setting at a time from a baseline model and trains each variant for 2 hours on the same data. The question is which settings model normal killer aim best, measured as reconstruction error (MSE) on matches the model never trained on.

It says **nothing about detecting cheaters**: the dataset has no labels. A lower val MSE is not automatically a better detector, because a model that rebuilds every window well also rebuilds unusual aim.

## Setup

| | |
|---|---|
| Data | Kill windows from the killer's view, 5 s before + 1 s after the kill: `(384 ticks, 9 channels)`. Processing is described in `data_processing.md` |
| Split | deduplicated and match-disjoint, seed 0. Train: 679 matches, 86,481 windows. Val: 146 matches, 18,315 windows. Test: not used |
| Input scaling | each channel scaled to mean 0, std 1 using train statistics only |
| Model | dilated 1D CNN autoencoder; the settings per variant are below |
| Loss | mean squared reconstruction error (MSE) on the scaled windows |
| Optimiser | Adam, constant learning rate (1e-3 unless the variant changes it), batch 256 |
| Stopping | 2-hour wall clock, checked at the end of each epoch; the epoch the time runs out in is finished |
| Selection | best val MSE (`best.pt`); the median val over the last 100 epochs is reported next to it |
| Environment | Python 3.13.3, PyTorch 2.11.0 + CUDA 12.8, NVIDIA RTX 3080 (10 GB) |

### Variants

| Variant | Config | Changed from base | Status | Run |
|---|---|---|---|---|
| base | `base.yaml` | — (width 64, latent 16, dilations [1, 2, 4, 8], lr 1e-3) | done | `20261120-174513_base` |
| width32 | `width32.yaml` | width 32 | done | `20261120-194845_width32` |
| width128 | `width128.yaml` | width 128 | done | `20261121-134031_width128` |
| latent8 | `latent8.yaml` | latent 8 | done | `20261121-154536_latent8` |
| latent32 | `latent32.yaml` | latent 32 | done | `20261121-192648_latent32` |
| dil_1_2 | `dil_1_2.yaml` | dilations [1, 2] | done | `20261121-215530_dil_1_2` |
| dil_1_32 | `dil_1_32.yaml` | dilations [1, 2, 4, 8, 16, 32] | done | `20261122-095255_dil_1_32` |
| lr3e-4 | `lr3e-4.yaml` | learning rate 3e-4 | done | `20261122-121755_lr3e-4` |

## Results

| Run | Variant | Params | Epochs | Steps | Training time | Best val MSE (epoch, time) | Median val, last 100 epochs | Final train MSE | Final val MSE | Stopped |
|---|---|---|---|---|---|---|---|---|---|---|
| `20261120-174513_base` | base | 202,009 | 1,629 | 550,602 | 2:00:03 | 0.00231 (581, 0:42:51) | 0.00339 | 0.00366 | 0.00365 | time budget |
| `20261120-194845_width32` | width32 | 51,865 | 3,041 | 1,027,858 | 2:00:01 | 0.00284 (2547, 1:40:37) | 0.00364 | 0.00426 | 0.00475 | time budget |
| `20261121-134031_width128` | width128 | 797,209 | 606 | 204,828 | 2:00:05 | 0.00207 (546, 1:48:15) | 0.00284 | 0.00345 | 0.00280 | time budget |
| `20261121-154536_latent8` | latent8 | 200,977 | 1,580 | 534,040 | 2:00:02 | 0.02502 (1217, 1:32:25) | 0.02668 | 0.02429 | 0.02670 | time budget |
| `20261121-192648_latent32` | latent32 | 204,073 | 1,572 | 531,336 | 2:00:03 | 0.00059 (1535, 1:57:06) | 0.00092 | 0.00190 | 0.00176 | time budget |
| `20261121-215530_dil_1_2` | dil_1_2 | 152,601 | 2,408 | 813,904 | 2:00:00 | 0.00170 (2154, 1:47:20) | 0.00224 | 0.00221 | 0.00241 | time budget |
| `20261122-095255_dil_1_32` | dil_1_32 | 251,417 | 1,237 | 418,106 | 2:00:04 | 0.00197 (1110, 1:47:45) | 0.00273 | 0.00313 | 0.00263 | time budget |
| `20261122-121755_lr3e-4` | lr3e-4 | 202,009 | 1,610 | 544,180 | 2:00:04 | 0.00172 (1586, 1:58:18) | 0.00188 | 0.00166 | 0.00177 | time budget |

| Run | Training windows/s, median (range) | Peak GPU memory | Data load |
|---|---|---|---|
| `20261120-174513_base` | 21,386 (18,090–21,481) | 1.71 GB | 0:05 |
| `20261120-194845_width32` | 39,953 (32,930–40,321) | 1.53 GB | 0:04 |
| `20261121-134031_width128` | 7,898 (7,088–8,132) | 2.06 GB | 0:09 |
| `20261121-154536_latent8` | 20,996 (18,226–21,106) | 1.71 GB | 0:04 |
| `20261121-192648_latent32` | 20,575 (6,798–21,479) | 1.71 GB | 0:04 |
| `20261121-215530_dil_1_2` | 31,785 (27,508–31,919) | 1.61 GB | 0:04 |
| `20261122-095255_dil_1_32` | 16,203 (13,456–16,335) | 1.80 GB | 0:09 |
| `20261122-121755_lr3e-4` | 21,378 (17,374–21,473) | 1.71 GB | 0:08 |

### Learning curve

Val MSE over each stretch of training time. Grouped by time, not by epoch, because width32 runs almost twice as many epochs in the same time.

| Run | Minutes | Epochs | Val median | Val min | Val max |
|---|---|---|---|---|---|
| `20261120-174513_base` | 0–15 | 203 | 0.00624 | 0.00334 | 0.51050 |
| | 15–30 | 203 | 0.00412 | 0.00282 | 0.21902 |
| | 30–60 | 407 | 0.00381 | 0.00231 | 0.14013 |
| | 60–90 | 407 | 0.00353 | 0.00249 | 0.04017 |
| | 90+ | 409 | 0.00324 | 0.00246 | 0.12753 |
| `20261120-194845_width32` | 0–15 | 384 | 0.01055 | 0.00472 | 0.59165 |
| | 15–30 | 384 | 0.00597 | 0.00387 | 0.09052 |
| | 30–60 | 754 | 0.00405 | 0.00299 | 0.04352 |
| | 60–90 | 754 | 0.00381 | 0.00297 | 0.24740 |
| | 90+ | 765 | 0.00357 | 0.00284 | 0.03440 |
| `20261121-134031_width128` | 0–15 | 75 | 0.01225 | 0.00412 | 0.47748 |
| | 15–30 | 77 | 0.00404 | 0.00292 | 0.17122 |
| | 30–60 | 152 | 0.00360 | 0.00238 | 0.02121 |
| | 60–90 | 150 | 0.00351 | 0.00239 | 0.02637 |
| | 90+ | 152 | 0.00304 | 0.00207 | 0.02989 |
| `20261121-154536_latent8` | 0–15 | 195 | 0.03952 | 0.03262 | 0.55019 |
| | 15–30 | 196 | 0.03127 | 0.02901 | 0.09325 |
| | 30–60 | 392 | 0.02838 | 0.02599 | 0.17435 |
| | 60–90 | 401 | 0.02675 | 0.02523 | 0.08825 |
| | 90+ | 396 | 0.02633 | 0.02502 | 0.04646 |
| `20261121-192648_latent32` | 0–15 | 194 | 0.00814 | 0.00327 | 0.52381 |
| | 15–30 | 200 | 0.00418 | 0.00189 | 0.33517 |
| | 30–60 | 400 | 0.00174 | 0.00096 | 0.07708 |
| | 60–90 | 388 | 0.00195 | 0.00085 | 0.19121 |
| | 90+ | 390 | 0.00106 | 0.00059 | 0.22205 |
| `20261121-215530_dil_1_2` | 0–15 | 300 | 0.00422 | 0.00251 | 0.46698 |
| | 15–30 | 301 | 0.00288 | 0.00204 | 0.16824 |
| | 30–60 | 602 | 0.00303 | 0.00202 | 0.07751 |
| | 60–90 | 602 | 0.00257 | 0.00184 | 0.06793 |
| | 90+ | 603 | 0.00219 | 0.00170 | 0.04673 |
| `20261122-095255_dil_1_32` | 0–15 | 154 | 0.01568 | 0.00619 | 0.59035 |
| | 15–30 | 154 | 0.00752 | 0.00393 | 0.36233 |
| | 30–60 | 309 | 0.00366 | 0.00255 | 0.14210 |
| | 60–90 | 309 | 0.00323 | 0.00211 | 0.07159 |
| | 90+ | 311 | 0.00255 | 0.00197 | 0.01296 |
| `20261122-121755_lr3e-4` | 0–15 | 195 | 0.02210 | 0.00963 | 0.59901 |
| | 15–30 | 199 | 0.00511 | 0.00368 | 0.01115 |
| | 30–60 | 401 | 0.00316 | 0.00240 | 0.00914 |
| | 60–90 | 407 | 0.00235 | 0.00192 | 0.00459 |
| | 90+ | 408 | 0.00200 | 0.00172 | 0.00613 |

### After the best epoch

| Run | Epochs after best | Epochs with val > 2× best | Max val |
|---|---|---|---|
| `20261120-174513_base` | 1,048 | 258 | 0.1275 |
| `20261120-194845_width32` | 494 | 19 | 0.0090 |
| `20261121-134031_width128` | 60 | 11 | 0.0299 |
| `20261121-154536_latent8` | 363 | 0 | 0.0465 |
| `20261121-192648_latent32` | 37 | 27 | 0.0152 |
| `20261121-215530_dil_1_2` | 254 | 18 | 0.0183 |
| `20261122-095255_dil_1_32` | 127 | 15 | 0.0130 |
| `20261122-121755_lr3e-4` | 24 | 0 | 0.0024 |

### Where the remaining error is (best checkpoint, val split)

| Channel | base | width32 | width128 | latent8 | latent32 | dil_1_2 | dil_1_32 | lr3e-4 |
|---|---|---|---|---|---|---|---|---|
| `d_yaw` | 0.00189 | 0.00167 | 0.00108 | 0.01934 | 0.00052 | 0.00174 | 0.00182 | 0.00084 |
| `d_pitch` | 0.00701 | 0.00722 | 0.00592 | 0.05784 | 0.00076 | 0.00603 | 0.00518 | 0.00564 |
| `ang_speed` | 0.00038 | 0.00058 | 0.00066 | 0.01517 | 0.00009 | 0.00013 | 0.00027 | 0.00045 |
| `ang_accel` | 0.00098 | 0.00095 | 0.00162 | 0.04039 | 0.00024 | 0.00048 | 0.00068 | 0.00090 |
| `ang_jerk` | 0.00108 | 0.00119 | 0.00203 | 0.03912 | 0.00032 | 0.00071 | 0.00095 | 0.00086 |
| `xhair_err` | 0.00016 | 0.00014 | 0.00014 | 0.00138 | 0.00006 | 0.00006 | 0.00022 | 0.00007 |
| `d_xhair_err` | 0.00549 | 0.00836 | 0.00470 | 0.02976 | 0.00238 | 0.00433 | 0.00545 | 0.00432 |
| `firing` | 0.00149 | 0.00242 | 0.00082 | 0.00357 | 0.00016 | 0.00030 | 0.00044 | 0.00065 |
| `speed_2d` | 0.00229 | 0.00307 | 0.00166 | 0.01856 | 0.00073 | 0.00148 | 0.00273 | 0.00176 |

| Run | Val MSE | Share of error in worst 10 windows | Worst 100 windows |
|---|---|---|---|
| `20261120-174513_base` | 0.00231 | 5.1% | 15.7% |
| `20261120-194845_width32` | 0.00284 | 7.9% | 19.6% |
| `20261121-134031_width128` | 0.00207 | 7.9% | 19.0% |
| `20261121-154536_latent8` | 0.02502 | 2.6% | 9.6% |
| `20261121-192648_latent32` | 0.00059 | 10.3% | 24.7% |
| `20261121-215530_dil_1_2` | 0.00170 | 7.0% | 17.9% |
| `20261122-095255_dil_1_32` | 0.00197 | 6.3% | 16.3% |
| `20261122-121755_lr3e-4` | 0.00172 | 9.1% | 22.5% |

Worst 10 val windows. "Top channel" is the channel with the most error in that window, and "share" is its part of the window's error.

| Run | Rank | Map | Weapon | Window MSE | Top channel | Share |
|---|---|---|---|---|---|---|
| `20261120-174513_base` | 1 | de_inferno | p90 | 0.4424 | `d_xhair_err` | 74% |
| | 2 | de_mirage | mp9 | 0.3418 | `d_xhair_err` | 81% |
| | 3 | de_inferno | ak47 | 0.2535 | `d_xhair_err` | 45% |
| | 4 | de_mirage | awp | 0.2511 | `ang_accel` | 28% |
| | 5 | de_mirage | ak47 | 0.1651 | `d_pitch` | 58% |
| | 6 | de_mirage | glock | 0.1470 | `d_xhair_err` | 75% |
| | 7 | de_nuke | ak47 | 0.1440 | `d_xhair_err` | 63% |
| | 8 | de_mirage | knife | 0.1370 | `d_xhair_err` | 79% |
| | 9 | de_inferno | ak47 | 0.1358 | `d_pitch` | 57% |
| | 10 | de_inferno | famas | 0.1352 | `d_xhair_err` | 84% |
| `20261120-194845_width32` | 1 | de_inferno | famas | 0.8747 | `d_xhair_err` | 96% |
| | 2 | de_inferno | m4a1_silencer | 0.7630 | `d_xhair_err` | 94% |
| | 3 | de_mirage | ak47 | 0.4475 | `ang_jerk` | 83% |
| | 4 | de_inferno | p90 | 0.4446 | `d_xhair_err` | 83% |
| | 5 | de_inferno | ak47 | 0.3447 | `d_xhair_err` | 58% |
| | 6 | de_mirage | mp9 | 0.3326 | `d_xhair_err` | 97% |
| | 7 | de_inferno | ak47 | 0.2853 | `d_pitch` | 55% |
| | 8 | de_inferno | ak47 | 0.2354 | `d_xhair_err` | 93% |
| | 9 | de_overpass | knife_t | 0.2162 | `d_xhair_err` | 92% |
| | 10 | de_anubis | knife_t | 0.1837 | `d_xhair_err` | 55% |
| `20261121-134031_width128` | 1 | de_inferno | m4a1 | 0.6511 | `ang_jerk` | 65% |
| | 2 | de_mirage | ak47 | 0.5355 | `ang_jerk` | 88% |
| | 3 | de_inferno | p90 | 0.3882 | `d_xhair_err` | 92% |
| | 4 | de_mirage | mp9 | 0.3214 | `d_xhair_err` | 93% |
| | 5 | de_inferno | ump45 | 0.2381 | `ang_jerk` | 33% |
| | 6 | de_dust2 | ssg08 | 0.2310 | `ang_jerk` | 40% |
| | 7 | de_mirage | ak47 | 0.1594 | `ang_jerk` | 43% |
| | 8 | de_inferno | bizon | 0.1587 | `d_xhair_err` | 46% |
| | 9 | de_inferno | ak47 | 0.1557 | `d_xhair_err` | 35% |
| | 10 | de_mirage | ak47 | 0.1428 | `d_pitch` | 57% |
| `20261121-154536_latent8` | 1 | de_inferno | ak47 | 3.0671 | `ang_jerk` | 28% |
| | 2 | de_vertigo | m4a1_silencer | 2.2396 | `ang_accel` | 23% |
| | 3 | de_nuke | ak47 | 1.1931 | `d_pitch` | 30% |
| | 4 | de_inferno | p90 | 0.9052 | `d_xhair_err` | 49% |
| | 5 | de_inferno | ak47 | 0.8853 | `ang_jerk` | 27% |
| | 6 | de_inferno | ak47 | 0.8713 | `d_pitch` | 46% |
| | 7 | de_overpass | taser | 0.8114 | `d_pitch` | 42% |
| | 8 | de_anubis | knife_butterfly | 0.7749 | `d_pitch` | 23% |
| | 9 | de_inferno | usp_silencer | 0.7356 | `ang_jerk` | 31% |
| | 10 | de_inferno | m4a1_silencer | 0.6347 | `ang_jerk` | 35% |
| `20261121-192648_latent32` | 1 | de_inferno | p90 | 0.3119 | `d_xhair_err` | 86% |
| | 2 | de_mirage | mp9 | 0.1865 | `d_xhair_err` | 92% |
| | 3 | de_inferno | glock | 0.1060 | `ang_jerk` | 61% |
| | 4 | de_mirage | ak47 | 0.0840 | `d_yaw` | 61% |
| | 5 | de_inferno | m4a1_silencer | 0.0722 | `firing` | 52% |
| | 6 | de_mirage | knife_gypsy_jackknife | 0.0721 | `d_xhair_err` | 89% |
| | 7 | de_anubis | p90 | 0.0720 | `d_pitch` | 40% |
| | 8 | de_inferno | ak47 | 0.0702 | `firing` | 36% |
| | 9 | de_inferno | ak47 | 0.0638 | `d_pitch` | 70% |
| | 10 | de_nuke | ak47 | 0.0635 | `d_xhair_err` | 75% |
| `20261121-215530_dil_1_2` | 1 | de_inferno | p90 | 0.3442 | `d_xhair_err` | 92% |
| | 2 | de_mirage | mp9 | 0.3168 | `d_xhair_err` | 98% |
| | 3 | de_mirage | ak47 | 0.2904 | `d_yaw` | 80% |
| | 4 | de_dust2 | ak47 | 0.2840 | `d_xhair_err` | 86% |
| | 5 | de_inferno | famas | 0.2096 | `d_xhair_err` | 41% |
| | 6 | de_inferno | ak47 | 0.2085 | `d_xhair_err` | 45% |
| | 7 | de_mirage | ak47 | 0.1734 | `ang_jerk` | 91% |
| | 8 | de_overpass | knife_t | 0.1345 | `d_xhair_err` | 59% |
| | 9 | de_inferno | awp | 0.1199 | `d_pitch` | 72% |
| | 10 | de_nuke | ak47 | 0.0997 | `d_xhair_err` | 80% |
| `20261122-095255_dil_1_32` | 1 | de_mirage | ak47 | 0.3984 | `ang_jerk` | 89% |
| | 2 | de_inferno | p90 | 0.3696 | `d_xhair_err` | 94% |
| | 3 | de_mirage | mp9 | 0.3610 | `d_xhair_err` | 92% |
| | 4 | de_mirage | glock | 0.1979 | `d_xhair_err` | 54% |
| | 5 | de_nuke | ak47 | 0.1739 | `d_xhair_err` | 69% |
| | 6 | de_inferno | ak47 | 0.1686 | `d_xhair_err` | 60% |
| | 7 | de_mirage | ak47 | 0.1601 | `d_yaw` | 56% |
| | 8 | de_nuke | m4a1 | 0.1555 | `d_xhair_err` | 79% |
| | 9 | de_inferno | ak47 | 0.1449 | `d_xhair_err` | 76% |
| | 10 | de_inferno | m4a1 | 0.1315 | `d_pitch` | 57% |
| `20261122-121755_lr3e-4` | 1 | de_inferno | ak47 | 0.8232 | `d_xhair_err` | 43% |
| | 2 | de_inferno | p90 | 0.3661 | `d_xhair_err` | 95% |
| | 3 | de_overpass | ak47 | 0.2936 | `d_pitch` | 68% |
| | 4 | de_mirage | ak47 | 0.2814 | `ang_jerk` | 49% |
| | 5 | de_mirage | mp9 | 0.2774 | `d_xhair_err` | 88% |
| | 6 | de_dust2 | m4a1_silencer | 0.2355 | `d_pitch` | 42% |
| | 7 | de_vertigo | ak47 | 0.1583 | `d_pitch` | 67% |
| | 8 | de_inferno | m4a1_silencer | 0.1520 | `d_xhair_err` | 43% |
| | 9 | de_vertigo | glock | 0.1406 | `d_pitch` | 66% |
| | 10 | de_inferno | m4a1_silencer | 0.1366 | `d_pitch` | 38% |

## Findings (8 of 8)

1. **Training is reproducible for a given seed.** The base run's first 398 epochs are identical to the 30-minute pilot's (`20261120-165434_cnn_ae`, same model and seed): same step count, train MSE and val MSE at every epoch. Base is effectively the pilot continued to 2 hours. Only the point where a run stops depends on time.
2. **The extra time helped base a little, early on.** Its best val went from 0.00282 (the pilot's best, epoch 251) to 0.00231 at epoch 581, 43 minutes in. It never beat that in the remaining 1,048 epochs (77 minutes). The typical val kept falling, though: the median per time band went 0.00381 → 0.00353 → 0.00324 over 30–120 minutes.
3. **Base is spiky.** After its best epoch, 258 of 1,048 epochs had more than twice the best val, up to 0.1275. With these spikes the best val is partly luck, so it's reported next to the median of the last 100 epochs.
4. **Width32 is smaller, faster and steadier, but worse.** It has 3.9× fewer parameters and trained 1.87× faster, so it ran 3,041 epochs to base's 1,629. Its best val is 23% higher than base's (0.00284 vs 0.00231). On the median of the last 100 epochs the gap is smaller, 7% (0.00364 vs 0.00339). It had only 19 epochs above twice its best, with a maximum of 0.0090.
5. **Width32 was still improving at the end.** Its best epoch came at 1:40:37 and its best val in each time band kept dropping, so 2 hours may not be enough for it to level off.
6. **Width32 loses mostly on crosshair-to-target change, firing and movement.** Compared with base, its largest increases are on `d_xhair_err` (0.00836 vs 0.00549), `firing` (0.00242 vs 0.00149) and `speed_2d` (0.00307 vs 0.00229). It is slightly lower on `d_yaw`, `ang_accel` and `xhair_err`. More of its error sits in a few windows: 7.9% in the worst 10 vs 5.1% for base.
7. **The worst windows look like the pilot's.** They are mostly rifle and SMG kills on Inferno and Mirage, dominated by sudden changes in crosshair-to-target angle (`d_xhair_err` tops 7 of base's worst 10 and 8 of width32's). Knife kills appear among them (base rank 8; width32 ranks 9 and 10); they are kept in the data on purpose (`docs/ClaudeMemory/Decisions/kill-windows-v1.md`).
8. **Base's lower total error didn't improve every channel.** Against the pilot's best checkpoint, `firing` error is higher at base's best (0.00149 vs 0.00053), while every other channel is lower.
9. **Width128 is the best of the width variants.** It has 3.9× the parameters of base and trained 2.7× slower (7,898 vs 21,386 windows/s), so it ran only 606 epochs. Even so, its best val is 10% lower than base's (0.00207 vs 0.00231) and its median over the last 100 epochs is 16% lower (0.00284 vs 0.00339).
10. **Wider is better on both measures so far.** From width 32 to 64 to 128, the best val goes 0.00284 → 0.00231 → 0.00207 and the median of the last 100 epochs goes 0.00364 → 0.00339 → 0.00284.
11. **Width128 was still improving at the end.** Its best epoch came at 1:48:15, 60 epochs before the end. Its lowest val was flat over 30–60 and 60–90 minutes (0.00238, 0.00239), then dropped to 0.00207 after 90 minutes.
12. **Width128 is better on most channels but worse on the rate-of-change channels.** Compared with base, its error is lower on `d_yaw` (0.00108 vs 0.00189), `d_pitch`, `d_xhair_err`, `firing` and `speed_2d`, but higher on `ang_jerk` (0.00203 vs 0.00108), `ang_accel` (0.00162 vs 0.00098) and `ang_speed` (0.00066 vs 0.00038). Its worst windows shift the same way: `ang_jerk` tops 5 of its worst 10, against none of base's. More of its error sits in a few windows (7.9% in the worst 10 vs 5.1% for base).
13. **Halving the latent is by far the largest effect so far.** Latent8 keeps 48 × 8 = 384 numbers per window instead of 768 (9× compression instead of 4.5×). Its best val is 10.8× base's (0.02502 vs 0.00231), and its median over the last 100 epochs is 0.02668.
14. **Latent8 is worse on every channel, unevenly.** Compared with base, its error is 2.4× higher on `firing`, 5–10× on `d_xhair_err`, `speed_2d`, `d_pitch`, `xhair_err` and `d_yaw`, and 36–41× on `ang_speed`, `ang_jerk` and `ang_accel`.
15. **Latent8's error is spread across all windows.** Only 2.6% of its error is in the worst 10 windows and 9.6% in the worst 100 (base: 5.1% and 15.7%). Its worst windows are a wider mix of weapons, including a taser, a knife and a pistol, with no single dominant channel.
16. **Latent8 was smooth and still slowly improving.** No epoch after its best went above twice the best. Its lowest val per time band went 0.02599 → 0.02523 → 0.02502 over 30–120 minutes, with the best at 1:32:25.
17. **Doubling the latent gives the lowest error so far, by a wide margin.** Latent32 keeps 48 × 32 = 1,536 numbers per window (2.25× compression instead of 4.5×) and has only 1.0% more parameters than base. Its best val is 3.9× lower than base's (0.00059 vs 0.00231) and 3.5× lower than width128's. Its median over the last 100 epochs is 3.7× lower than base's (0.00092 vs 0.00339).
18. **The latent size has the largest effect of any setting so far.** From latent 8 to 16 to 32, the best val goes 0.02502 → 0.00231 → 0.00059 and the median of the last 100 epochs 0.02668 → 0.00339 → 0.00092. A wider bottleneck lets more of each window through, so this measures how much the model can pass on, not that it models normal aim better; a model that passes everything through also rebuilds unusual aim.
19. **Latent32 is lower on every channel, most on `d_pitch` and `firing`.** Compared with base, its error is about 9× lower on `d_pitch` (0.00076 vs 0.00701) and `firing` (0.00016 vs 0.00149), about 3–4× lower on `d_yaw`, `ang_speed`, `ang_accel`, `ang_jerk` and `speed_2d`, and 2.3× lower on `d_xhair_err`. `d_xhair_err` is now by far its largest channel (0.00238, 3.1× the next, `d_pitch`).
20. **Latent32's error is the most concentrated so far.** 10.3% of it is in the worst 10 val windows and 24.7% in the worst 100 (base: 5.1% and 15.7%). Across the latent sizes the worst-10 share goes 2.6% → 5.1% → 10.3%. Its two worst windows have the same map and weapon as base's two worst (Inferno P90, Mirage MP9), both dominated by `d_xhair_err`. `firing` tops 2 of its worst 10, which it does for no other variant.
21. **Latent32 was still improving at the end and stayed spiky.** Its best came at 1:57:06, 37 epochs before the end. Its lowest val per time band went 0.00096 → 0.00085 → 0.00059 over 30–120 minutes, and val reached 0.222 after 90 minutes. Twice its best is only 0.00117, so 27 of the 37 epochs after the best are above it.
22. **Fewer dilation levels beat base on both measures.** dil_1_2 has base's width, latent and 768-number bottleneck, with two dilated layers on each side instead of four, so its dilated layers see 9 ticks at full resolution instead of 33. It has 24% fewer parameters (152,601 vs 202,009) and trained 1.49× faster, so it ran 2,408 epochs to base's 1,629. Its best val is 26% lower than base's (0.00170 vs 0.00231) and its median over the last 100 epochs is 34% lower (0.00224 vs 0.00339).
23. **The gain isn't only from the extra epochs.** At base's best step (196,378), dil_1_2's lowest val so far was already 0.00204 against base's 0.00231. It first went below base's best at epoch 318, 15:52 in.
24. **dil_1_2 is second only to latent32 and beats width128** (best 18% lower, median 21% lower) with about a fifth of width128's parameters. Unlike latent32, it keeps the same bottleneck as base.
25. **Its largest gains are on `firing` and the rate-of-change channels.** Compared with base, its error is 5.0× lower on `firing` (0.00030 vs 0.00149), about 2.9× lower on `ang_speed`, 2.7× on `xhair_err`, 2.0× on `ang_accel` and 1.5× on `ang_jerk`, and 8–35% lower on `d_yaw`, `d_pitch`, `d_xhair_err` and `speed_2d`. Width128 was worse than base on `ang_speed`, `ang_accel` and `ang_jerk`.
26. **dil_1_2 was calmer than base and still improving.** After its best, 18 of 254 epochs were above twice the best, with a maximum of 0.0183 (base: 258 of 1,048, up to 0.1275). The highest val per time band fell in every band, from 0.467 to 0.0467. Its lowest val per band went 0.00202 → 0.00184 → 0.00170 over 30–120 minutes, with the best at 1:47:20.
27. **Its worst windows are the familiar ones.** `d_xhair_err` tops 7 of its worst 10, and its two worst again have the same map and weapon as base's two worst (Inferno P90, Mirage MP9). 7.0% of its error is in the worst 10 windows and 17.9% in the worst 100 (base: 5.1% and 15.7%).
28. **More dilation levels also beat base, by less.** dil_1_32 has base's width, latent and 768-number bottleneck, with six dilated layers on each side instead of four, so its dilated layers see 129 ticks (about 2 s) at full resolution instead of 33. It has 24% more parameters (251,417 vs 202,009) and trained 1.32× slower (16,203 vs 21,386 windows/s), so it ran 1,237 epochs to base's 1,629. Its best val is about 15% lower than base's (0.00197 vs 0.00231) and its median over the last 100 epochs about 20% lower (0.00273 vs 0.00339).
29. **Base's dilations are the worst of the three tried.** On both measures the order is dil_1_2, dil_1_32, base: best val 0.00170, 0.00197, 0.00231; median of the last 100 epochs 0.00224, 0.00273, 0.00339. Cutting the reach from 33 to 9 ticks and raising it to 129 both lowered the error, so it doesn't fall steadily in either direction. With one seed per variant, this test can't tell whether [1, 2, 4, 8] is truly worse than both, or base's run is the odd one out.
30. **dil_1_32 is third overall, just ahead of width128.** By both best val and median the order is latent32, dil_1_2, dil_1_32, width128, base, width32, latent8. Against width128 its best is 5% lower and its median 4% lower, with under a third of width128's parameters. Against dil_1_2 its best is 16% higher and its median 22% higher.
31. **It started slower than base and caught up only after an hour.** Its median val was 2.5× base's in the first 15 minutes (0.01568 vs 0.00624) and 1.8× in 15–30 (0.00752 vs 0.00412). At base's best step (196,378) its lowest val was 0.00255 against base's 0.00231, and it was still 0.00255 at 60 minutes. It first went below base's best at epoch 895, 1:26:55 in. At its own last step (418,106), base's lowest was still 0.00231, so at equal steps it ends ahead. dil_1_2, by contrast, was already ahead at base's best step (finding 23).
32. **Its largest gain is on `firing`; it is worse than base on `xhair_err` and `speed_2d`.** Compared with base, its error is 3.4× lower on `firing` (0.00044 vs 0.00149), 1.35–1.44× lower on `d_pitch`, `ang_speed` and `ang_accel`, 12% lower on `ang_jerk`, and about the same on `d_yaw` and `d_xhair_err`. It is 19% higher on `speed_2d` (0.00273 vs 0.00229) and higher on `xhair_err` (0.00022 vs 0.00016), the highest `xhair_err` of any variant except latent8. Against dil_1_2 it is higher on every channel except `d_pitch` (0.00518 vs 0.00603), most on `xhair_err` (about 3–4×), `ang_speed` (about 2×) and `speed_2d` (1.8×).
33. **dil_1_32 was the calmest late in training and still improving.** After 90 minutes its val never went above 0.0130, the lowest maximum of any variant in that band (base: 0.1275). After its best, 15 of 127 epochs were above twice the best. Its lowest val per band went 0.00255 → 0.00211 → 0.00197 over 30–120 minutes, with the best at 1:47:45.
34. **Its worst windows are mostly the familiar ones.** `d_xhair_err` tops 7 of its worst 10, and its ranks 2 and 3 have the same map and weapon as base's two worst (Inferno P90, Mirage MP9). Its worst is a Mirage AK-47 window dominated by `ang_jerk` (89%); width32, width128 and dil_1_2 also each have a Mirage AK-47 window topped by `ang_jerk` in their worst 10. 6.3% of its error is in the worst 10 windows and 16.3% in the worst 100 (base: 5.1% and 15.7%).
35. **A lower learning rate beats base on both measures, most on the median.** lr3e-4 is base with the learning rate cut from 1e-3 to 3e-4: the same model, the same 202,009 parameters and the same speed (21,378 vs 21,386 windows/s), so it ran 1,610 epochs to base's 1,629. Its best val is 26% lower than base's (0.00172 vs 0.00231) and its median over the last 100 epochs 45% lower (0.00188 vs 0.00339).
36. **Its spikes are gone.** After 15 minutes its val never went above 0.0112; every other variant reached 0.09 or more between 15 and 30 minutes. Its highest val after 90 minutes, 0.00613, is the lowest of any variant (dil_1_32: 0.01296; base: 0.1275), and none of the 24 epochs after its best went above twice the best. Its median over the last 100 epochs is only 9% above its best (base: 47%). Base's spikes (finding 3) go away at the lower rate. All other variants ran at 1e-3, so their best vals carry the same spikiness.
37. **It started slower, overtook base after an hour and was still improving at the end.** Its median val was 3.5× base's in the first 15 minutes (0.02210 vs 0.00624) and 1.24× in 15–30, then below base's from 30 minutes on (0.00316 vs 0.00381 in 30–60). At base's best time (42:51) its lowest val was 0.00289 against base's 0.00231. It first went below base's best at epoch 854, 1:04:17 in. Its lowest val per band went 0.00240 → 0.00192 → 0.00172 over 30–120 minutes, with the best at 1:58:18, 24 epochs before the end.
38. **Final order of the eight.** By best val: latent32 0.00059, dil_1_2 0.00170, lr3e-4 0.00172, dil_1_32 0.00197, width128 0.00207, base 0.00231, width32 0.00284, latent8 0.02502. By the median of the last 100 epochs lr3e-4 moves up to second (0.00188), 16% below dil_1_2 (0.00224); its best val is within 1% of dil_1_2's.
39. **Same total as dil_1_2, different channels.** Compared with base, its error is 2.2–2.3× lower on `d_yaw` and `firing`, about 2× lower on `xhair_err`, 1.24–1.30× lower on `d_pitch`, `ang_jerk`, `d_xhair_err` and `speed_2d`, and 8% lower on `ang_accel`. It is 18% higher on `ang_speed`, the only channel where it is worse than base. Its `d_yaw` error (0.00084) is the lowest of any variant except latent32. Against dil_1_2 it is about 2× lower on `d_yaw`, about the same on `d_xhair_err` and `xhair_err`, and higher on `ang_speed` (about 3.5×), `firing` (2.2×), `ang_accel` (1.9×), `ang_jerk` and `speed_2d` (1.2×).
40. **More of its error sits in a few windows, and `d_pitch` leads more of them.** 9.1% of its error is in the worst 10 windows and 22.5% in the worst 100 (base: 5.1% and 15.7%); only latent32 is more concentrated. Its worst window (Inferno AK-47, 0.8232) has 43% of its error on `d_xhair_err`, and base's two worst (Inferno P90, Mirage MP9) are its ranks 2 and 5. `d_pitch` tops 5 of its worst 10, more than any other variant, and Overpass, Dust2 and Vertigo appear among them.

## What these runs do not show

- **Detection of cheaters:** CSDS has no labels. A labelled check on CS2CD is planned for later.
- **Generalisation to new players:** the same person can appear in train and val matches (no player identity in CSDS), so val may be optimistic for unseen players.
- **Test-set performance:** the test split was not used.
- **Variation between seeds:** one seed per variant. A rerun with the same seed gives the same curve (finding 1) but may stop at a slightly different epoch.

## Sources

| Numbers | Source |
|---|---|
| All tables | `python -m eval.summarise_run runs/20261120-174513_base runs/20261120-194845_width32 runs/20261121-134031_width128 runs/20261121-154536_latent8 runs/20261121-192648_latent32 runs/20261121-215530_dil_1_2 runs/20261122-095255_dil_1_32 runs/20261122-121755_lr3e-4` |
| Matched-step and matched-time comparisons (findings 23, 31, 37) | `runs/20261120-174513_base/metrics.jsonl`, `runs/20261121-215530_dil_1_2/metrics.jsonl`, `runs/20261122-095255_dil_1_32/metrics.jsonl`, `runs/20261122-121755_lr3e-4/metrics.jsonl` |
| Dilated-layer reach (findings 22, 28) | `models/cnn_ae.py`: kernel 3, so each layer adds 2 × dilation ticks |
| Setup, environment | each run's `config.yaml` and `train.log` |
| Epochs, losses, times, learning curve, spikes | each run's `metrics.jsonl` |
| Speed, GPU memory, data load | `train.log` progress lines |
| Per-channel error, worst windows | `best.pt` evaluated on the val split with the run's `norm_stats.json` |
| Pilot comparison (findings 1, 2, 8) | `runs/20261120-165434_cnn_ae/metrics.jsonl`; `eval.summarise_run` on that run |
