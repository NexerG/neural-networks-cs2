# All training runs: what they learned from, how they differ, what they gave

**Status:** every run so far, 2026-11-20 to 2026-11-25, plus `tf_ctx` of 2026-12-06 (§7) · **Seed:** 0 for all · **Hardware:** NVIDIA RTX 3080 (10 GB), Python 3.13.3, PyTorch 2.11.0 + CUDA 12.8; §7 on the VU MIF HPC (below) · **Commit:** none (the project isn't a git repository yet); §7 at `91210c3`

Runs are only compared with runs of the same length: 30 minutes with 30 minutes, 4 minutes with 4 minutes, 2 hours with 2 hours. No run is a reference that the others are measured against; every run is listed with its full settings. Config names such as `base` are just file names.

## 1. What the models learn from

| | CSDS (unlabelled) | CS2CD (labelled) |
|---|---|---|
| What it is | CS2 matches from December 2023, 1,041 distinct matches after removing duplicates | CS2 matches from Hugging Face `CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection`, 795 matches, 64 tick |
| Labels | none | per player per match: listed as cheater or not. The 317 matches with a cheater were checked by hand; the 478 without were not |
| Used by | all autoencoders (training and val); indirectly dil_1_32 fitted, whose encoder starts from dil_1_32 | the supervised CNN (training, val, test); the autoencoders are only scored on it, never trained on it |
| Overlap | | none: 0 of 795 CS2CD matches share ≥ 80% of their kills with a CSDS match |
| Split | by match, seed 0: train 679 matches / 86,481 windows, val 146 / 18,315, test not used | by match, seed 0, 70/15/15: train 555 matches / 5,074 player-matches (891 cheaters), val 119 / 1,084 (200), test 119 / 1,089 (188) |

**One window** = one kill seen from the killer: 5 s before + 1 s after the kill, 384 ticks × 9 channels. The same extraction is used for both datasets.

| Channel | Meaning | Unit |
|---|---|---|
| `d_yaw` | horizontal aim change per tick | degrees |
| `d_pitch` | vertical aim change per tick | degrees |
| `ang_speed` | how fast the aim moves | degrees per tick |
| `ang_accel` | change in aim speed | degrees per tick² |
| `ang_jerk` | change in aim acceleration (sharp flicks) | degrees per tick³ |
| `xhair_err` | angle between crosshair and the victim | degrees |
| `d_xhair_err` | change in that angle per tick | degrees |
| `firing` | shot fired this tick | 0 / 1 |
| `speed_2d` | horizontal movement speed | units per second |

**Input scaling.** All runs except the 4-minute group divide each channel by its typical spread on the training data, after subtracting its average. The 4-minute group uses the raw game values unchanged (`data.raw: true`).

## 2. The two kinds of model

| | Autoencoder | Supervised CNN |
|---|---|---|
| Task while training | rebuild each window from a squeezed code | say whether a player-match is a cheater |
| Sees cheater labels | no | yes |
| Input | one window | all of one player's windows in one match (a "bag") |
| Layers | dilated 1D CNN encoder → 1×1 squeeze to the code → mirror-image decoder | the same encoder (no squeeze) → attention over the player's windows → one output |
| Training loss | squared rebuild error (MSE) | cross-entropy on the yes/no label, cheaters weighted 4.69× |
| Cheater score | mean rebuild error over the player's windows | the model's output |
| Optimiser, batch | Adam, 256 windows | Adam, 32 bags |
| Code | `models/cnn_ae.py`, `train/train_ae.py` | `models/cnn_mil.py`, `train/train_mil.py` |

Full layer tables: `cs2cd_cnn_report.md`, section *Layers*.

## 3. How results are measured

| Measure | Plain meaning | Better |
|---|---|---|
| Val MSE | average squared rebuild error on CSDS val matches the model never trained on. On scaled inputs, an MSE of 0.01 means 1% of a channel's normal variation is left unexplained | lower |
| Share of channel variation left | val MSE of one channel ÷ that channel's spread² on CSDS train. 0 = rebuilt perfectly; 1 = no better than always guessing the channel's average. Makes raw and scaled runs comparable | lower |
| PR-AUC | when the model puts a player near the top of its suspicion list, how often are they really a cheater, averaged over all cut-offs. Compare with the *chance* row | higher |
| ROC-AUC | pick one cheater and one legit player at random: how often does the cheater score higher? 0.5 = coin flip | higher |
| Precision@k | of the k most suspicious players, the share that are real cheaters | higher |
| Recall at 1% FPR | share of cheaters caught when only 1 in 100 legit players may be flagged | higher |
| *Hand-checked* / *All* | hand-checked = only matches where every player was reviewed; all = also the unreviewed matches, whose players count as legit | |

## 4. 30-minute runs

| Run | Model | Settings | Scaling | Params | Epochs | Best val MSE (epoch, time) | Final val MSE |
|---|---|---|---|---|---|---|---|
| `cnn_ae` | Autoencoder | width 64, code 16, dilations [1, 2, 4, 8], lr 1e-3 | scaled | 202,009 | 399 | 0.0028 (251, 18:52) | 0.0038 |
| `cnn_ae_3s` | Autoencoder, 3 s windows | not comparable: its split had duplicate matches across train / val / test | scaled | | 604 | invalid | invalid |

- There is only one valid 30-minute run, so this group has no head-to-head. It showed the pipeline works and the model doesn't memorise its training matches: train and val error stay together.
- Not scored on CS2CD.

## 5. 4-minute runs: raw game values

The four autoencoder settings that detected cheaters best in the 2-hour group, retrained for 4 minutes on unscaled inputs. Configs `configs/raw/*.yaml`.

### Settings

| Run | Width | Code size | Dilations | Learning rate | Params |
|---|---|---|---|---|---|
| `dil_1_32` | 64 | 16 | [1, 2, 4, 8, 16, 32] | 1e-3 | 251,417 |
| `width32` | 32 | 16 | [1, 2, 4, 8] | 1e-3 | 51,865 |
| `base` | 64 | 16 | [1, 2, 4, 8] | 1e-3 | 202,009 |
| `latent32` | 64 | 32 | [1, 2, 4, 8] | 1e-3 | 204,073 |

### Rebuilding CSDS val

| Run | Epochs in 4 min | Best val MSE, raw units (epoch) | Share of channel variation left, mean of 9 channels |
|---|---|---|---|
| `dil_1_32` | 41 | 1.26772 (41) | 0.670 |
| `width32` | 99 | 0.87160 (97) | 0.611 |
| `base` | 53 | 0.91724 (53) | 0.621 |
| `latent32` | 53 | 0.92227 (51) | 0.628 |

Share of each channel's variation left unexplained (1.0 = learned nothing):

| Channel | `dil_1_32` | `width32` | `base` | `latent32` |
|---|---|---|---|---|
| `d_yaw` | 1.039 | 1.031 | 1.033 | 1.038 |
| `d_pitch` | 1.055 | 1.025 | 1.066 | 1.074 |
| `ang_speed` | 0.368 | 0.242 | 0.241 | 0.249 |
| `ang_accel` | 1.025 | 0.954 | 0.950 | 0.945 |
| `ang_jerk` | 1.059 | 1.051 | 1.052 | 1.052 |
| `xhair_err` | 0.0012 | 0.0003 | 0.0004 | 0.0004 |
| `d_xhair_err` | 0.279 | 0.161 | 0.163 | 0.169 |
| `firing` | 1.208 | 1.031 | 1.085 | 1.125 |
| `speed_2d` | 0.0005 | 0.0001 | 0.0002 | 0.0002 |

**The same settings and seed with scaled inputs, over the same first 4 minutes.** Taken from the first 4 minutes of the 2-hour runs in section 6; on scaled inputs, val MSE is already the share of variation left:

| Settings | Raw, mean share left (4 min) | Scaled, best val MSE by 4:00 (epoch) |
|---|---|---|
| `dil_1_32` | 0.670 | 0.034 (41) |
| `width32` | 0.611 | 0.014 (100) |
| `base` | 0.621 | 0.012 (53) |
| `latent32` | 0.628 | 0.009 (51) |

### Detecting CS2CD cheaters (all 795 matches; the model never trained on CS2CD)

| Run | Matches | Player-matches | Cheaters | PR-AUC | ROC-AUC | Precision@100 | Precision@500 | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|---|
| Random guessing | Hand-checked | 2,686 | 1,279 | 0.4762 | 0.5000 | 0.4762 | 0.4762 | 0.0100 |
| `dil_1_32` | Hand-checked | 2,686 | 1,279 | 0.5397 | 0.5587 | 0.72 | 0.516 | 0.0438 |
| `width32` | Hand-checked | 2,686 | 1,279 | 0.5321 | 0.5411 | 0.69 | 0.520 | 0.0453 |
| `base` | Hand-checked | 2,686 | 1,279 | 0.5346 | 0.5465 | 0.69 | 0.522 | 0.0453 |
| `latent32` | Hand-checked | 2,686 | 1,279 | 0.5370 | 0.5506 | 0.68 | 0.526 | 0.0453 |
| Random guessing | All | 7,247 | 1,279 | 0.1765 | 0.5000 | 0.1765 | 0.1765 | 0.0100 |
| `dil_1_32` | All | 7,247 | 1,279 | 0.2175 | 0.5493 | 0.48 | 0.268 | 0.0391 |
| `width32` | All | 7,247 | 1,279 | 0.2031 | 0.5103 | 0.48 | 0.248 | 0.0383 |
| `base` | All | 7,247 | 1,279 | 0.2059 | 0.5185 | 0.48 | 0.250 | 0.0383 |
| `latent32` | All | 7,247 | 1,279 | 0.2073 | 0.5233 | 0.45 | 0.250 | 0.0391 |

Flagged = score above the 99th percentile of CSDS val players (1% of normal players):

| Run | Line | CS2CD cheaters flagged | CS2CD legit flagged, hand-checked | CS2CD legit flagged, all |
|---|---|---|---|---|
| `dil_1_32` | 4.890 | 4.0% | 0.5% | 1.1% |
| `width32` | 4.186 | 3.9% | 0.3% | 1.1% |
| `base` | 4.166 | 4.0% | 0.3% | 1.1% |
| `latent32` | 4.258 | 4.0% | 0.3% | 1.1% |

### Supervised CNN, 4 minutes, raw values

Run `cnn_mil` (`configs/raw/cnn_mil.yaml`): same settings and seed as the 2-hour supervised CNN in 6b, unscaled inputs, 4-minute budget. 44 epochs; best val PR-AUC 0.6990 at epoch 18 (1:35). The rescaled supervised CNN reached its best (val 0.7179) at epoch 9 (1:21), inside the first 4 minutes of its 2-hour run, so its saved model is listed here too. The test split is the same 1,089 player-matches for every row.

| Model | Inputs | Matches | PR-AUC | PR-AUC 95% CI | ROC-AUC | Precision@50 | Precision@100 | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|---|
| Random guessing | | Hand-checked | 0.4653 | | 0.5000 | 0.4653 | 0.4653 | 0.0100 |
| Supervised CNN | raw | Hand-checked | 0.8490 | 0.782–0.911 | 0.8714 | 0.92 | 0.92 | 0.0957 |
| Supervised CNN | rescaled | Hand-checked | 0.8363 | 0.763–0.894 | 0.8565 | 0.94 | 0.88 | 0.1596 |
| Simple baseline | rescales itself | Hand-checked | 0.8293 | 0.757–0.893 | 0.8568 | 0.92 | 0.87 | 0.1755 |
| Autoencoder `dil_1_32` | raw | Hand-checked | 0.5194 | 0.442–0.609 | 0.5725 | 0.44 | 0.53 | 0.0213 |
| Random guessing | | All | 0.1726 | | 0.5000 | 0.1726 | 0.1726 | 0.0100 |
| Supervised CNN | raw | All | 0.6609 | 0.542–0.776 | 0.9008 | 0.68 | 0.79 | 0.0957 |
| Supervised CNN | rescaled | All | 0.6293 | 0.505–0.750 | 0.8917 | 0.72 | 0.71 | 0.0957 |
| Simple baseline | rescales itself | All | 0.6356 | 0.513–0.749 | 0.8969 | 0.72 | 0.72 | 0.1223 |
| Autoencoder `dil_1_32` | raw | All | 0.1921 | 0.140–0.260 | 0.5414 | 0.16 | 0.21 | 0.0213 |

### What the 4-minute group shows

- **On raw values the models learn the big-number channels and skip the small ones.** Crosshair error (degrees, up to 180) and movement speed (around 100 u/s) are rebuilt almost perfectly. Yaw change, pitch change, acceleration, jerk and firing stay at ~1.0, no better than guessing the average. Those are the aim channels where flicks and snaps show up.
- **The reason:** the rebuild error adds up squared differences in game units. Being 30 u/s off on speed costs 900; missing a 0.5° pitch flick entirely costs 0.25. Training spends its effort where the error is largest.
- **With the same 4 minutes, settings and seed, scaled inputs leave 1–3% of the variation unexplained; raw leaves 61–67%.**
- **Detection on raw values is weak and nearly identical across the four** (hand-checked PR-AUC 0.532–0.540 vs 0.476 chance). With the aim channels unlearned, the four settings end up as much the same model.
- **The supervised CNN does about as well on raw values as rescaled.** On test, raw is slightly higher on PR-AUC (0.849 vs 0.836 hand-checked, 0.661 vs 0.629 all) and lower at 1% FPR on hand-checked (0.096 vs 0.160). On val it was lower (0.699 vs 0.718). All intervals overlap: a tie, not a win. Its loss is on the cheater label, not on rebuilding game units, so the big-number channels don't crowd out the aim channels the way they do for the autoencoder.
- **Raw values hurt the autoencoder, not the supervised CNN.** On the same test players, the raw autoencoder is close to chance (hand-checked PR-AUC 0.519 vs 0.465).
- The 4-minute autoencoders were not compared with the 2-hour runs on detection: scaled autoencoders have no saved 4-minute checkpoint.

## 6. 2-hour runs

### 6a. Eight autoencoders on CSDS (scaled)

Configs `configs/test1/*.yaml`.

| Run | Width | Code size | Dilations | Learning rate | Params | Epochs | Windows/s |
|---|---|---|---|---|---|---|---|
| `base` | 64 | 16 | [1, 2, 4, 8] | 1e-3 | 202,009 | 1,629 | 21,386 |
| `width32` | 32 | 16 | [1, 2, 4, 8] | 1e-3 | 51,865 | 3,041 | 39,953 |
| `width128` | 128 | 16 | [1, 2, 4, 8] | 1e-3 | 797,209 | 606 | 7,898 |
| `latent8` | 64 | 8 | [1, 2, 4, 8] | 1e-3 | 200,977 | 1,580 | 20,996 |
| `latent32` | 64 | 32 | [1, 2, 4, 8] | 1e-3 | 204,073 | 1,572 | 20,575 |
| `dil_1_2` | 64 | 16 | [1, 2] | 1e-3 | 152,601 | 2,408 | 31,785 |
| `dil_1_32` | 64 | 16 | [1, 2, 4, 8, 16, 32] | 1e-3 | 251,417 | 1,237 | 16,203 |
| `lr3e-4` | 64 | 16 | [1, 2, 4, 8] | 3e-4 | 202,009 | 1,610 | 21,378 |

**Rebuilding CSDS val**, sorted best first:

| Rank | Run | Best val MSE | Best epoch | Minutes to best | Median val, last 100 epochs | Final val MSE |
|---|---|---|---|---|---|---|
| 1 | `latent32` | 0.00059 | 1,535 | 117.1 | 0.00092 | 0.00176 |
| 2 | `dil_1_2` | 0.00170 | 2,154 | 107.3 | 0.00224 | 0.00241 |
| 3 | `lr3e-4` | 0.00172 | 1,586 | 118.3 | 0.00188 | 0.00177 |
| 4 | `dil_1_32` | 0.00197 | 1,110 | 107.8 | 0.00273 | 0.00263 |
| 5 | `width128` | 0.00207 | 546 | 108.3 | 0.00284 | 0.00280 |
| 6 | `base` | 0.00231 | 581 | 42.9 | 0.00339 | 0.00365 |
| 7 | `width32` | 0.00284 | 2,547 | 100.6 | 0.00364 | 0.00475 |
| 8 | `latent8` | 0.02502 | 1,217 | 92.4 | 0.02668 | 0.02670 |

**Detecting CS2CD cheaters** (all 795 matches, never trained on), sorted by hand-checked PR-AUC:

| Rank | Run | PR-AUC, hand-checked | ROC-AUC, hand-checked | Recall at 1% FPR, hand-checked | PR-AUC, all | ROC-AUC, all | Cheaters flagged | Legit flagged, all |
|---|---|---|---|---|---|---|---|---|
| | Random guessing | 0.4762 | 0.5000 | 0.0100 | 0.1765 | 0.5000 | | |
| 1 | `dil_1_32` | 0.6816 | 0.6636 | 0.1087 | 0.3296 | 0.6317 | 10.3% | 1.8% |
| 2 | `width32` | 0.6743 | 0.6530 | 0.1063 | 0.3241 | 0.6202 | 8.6% | 1.4% |
| 3 | `base` | 0.6576 | 0.6453 | 0.0782 | 0.3036 | 0.6121 | 7.6% | 1.5% |
| 4 | `latent32` | 0.6533 | 0.6330 | 0.1032 | 0.3006 | 0.5993 | 10.1% | 1.8% |
| 5 | `lr3e-4` | 0.6046 | 0.5929 | 0.0711 | 0.2580 | 0.5571 | 7.0% | 1.3% |
| 6 | `width128` | 0.6045 | 0.5976 | 0.0751 | 0.2530 | 0.5586 | 7.0% | 1.4% |
| 7 | `dil_1_2` | 0.6043 | 0.5958 | 0.0790 | 0.2537 | 0.5576 | 7.0% | 1.5% |
| 8 | `latent8` | 0.5671 | 0.5761 | 0.0547 | 0.2239 | 0.5330 | 5.3% | 1.4% |

*Flagged* = score above the 99th percentile of CSDS val players.

### 6b. Supervised CNN on CS2CD

| Run | Settings | Scaling | Params | Epochs | Best epoch (time) | Best val PR-AUC |
|---|---|---|---|---|---|---|
| Supervised CNN (`cnn_mil`) | width 64, dilations [1, 2, 4, 8, 16, 32] (as `dil_1_32`), attention size 64, lr 1e-3, 32 bags per batch | scaled with CS2CD train | 129,538 | 1,277 | 9 (1.3 min) | 0.7179 |
| dil_1_32 fitted (`cnn_mil_ae_init`) | as Supervised CNN, but the encoder layers start from dil_1_32's trained encoder instead of random values; stops after 30 min without a better val PR-AUC | scaled with CSDS train (dil_1_32's) | 129,538 | 368 (stopped at 32 min) | 22 (2.0 min) | 0.7246 |

After epoch ~20 the model memorises its 5,074 training player-matches: train loss reaches 0 and val PR-AUC drops to ~0.55–0.59. The saved model is from epoch 9.

dil_1_32 fitted starts higher (val PR-AUC 0.690 after epoch 1, against 0.621 for the Supervised CNN) and also memorises its training set: train loss reaches 0 and val PR-AUC settles near 0.60. It stopped 30 min after its best epoch. The Supervised CNN never beat its epoch-9 value in 2 h, so the same 30-minute stop would have kept the same saved model.

**Test split, same 1,089 player-matches for every model.** Two other scorers are included for comparison:
- the best 2-hour autoencoder (`dil_1_32`);
- the simple baseline: logistic regression on each player's per-channel average and spread, fitted on the CS2CD train split.

| Model | Matches | PR-AUC | PR-AUC 95% CI | ROC-AUC | Precision@50 | Precision@100 | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|
| Random guessing | Hand-checked | 0.4653 | | 0.5000 | 0.4653 | 0.4653 | 0.0100 |
| dil_1_32 fitted | Hand-checked | 0.8944 | 0.839–0.934 | 0.8888 | 1.00 | 0.96 | 0.3830 |
| Supervised CNN | Hand-checked | 0.8363 | 0.763–0.894 | 0.8565 | 0.94 | 0.88 | 0.1596 |
| Simple baseline | Hand-checked | 0.8293 | 0.757–0.893 | 0.8568 | 0.92 | 0.87 | 0.1755 |
| dil_1_32 | Hand-checked | 0.6768 | 0.594–0.758 | 0.6658 | 0.82 | 0.70 | 0.1436 |
| Random guessing | All | 0.1726 | | 0.5000 | 0.1726 | 0.1726 | 0.0100 |
| dil_1_32 fitted | All | 0.6849 | 0.564–0.805 | 0.9045 | 0.78 | 0.78 | 0.1915 |
| Supervised CNN | All | 0.6293 | 0.505–0.750 | 0.8917 | 0.72 | 0.71 | 0.0957 |
| Simple baseline | All | 0.6356 | 0.513–0.749 | 0.8969 | 0.72 | 0.72 | 0.1223 |
| dil_1_32 | All | 0.2991 | 0.209–0.412 | 0.6222 | 0.50 | 0.40 | 0.0479 |

**Yes / no answers on the test split** (all 119 matches: 188 cheaters, 901 legit). Each line was fixed on val before test was scored. The 50% rule uses each CNN's own 50% line, which flags 11.9% of val legit players for the Supervised CNN and 7.7% for dil_1_32 fitted; dil_1_32 gets the line that flags the same share as the Supervised CNN (11.8%).

| Cut-off rule | Model | Cheaters caught | Cheaters missed | Legit wrongly accused | Real cheaters among "yes" |
|---|---|---|---|---|---|
| 1% false alarms | Supervised CNN | 36/188 (19.1%) | 152 | 14/901 (1.6%) | 72.0% |
| 1% false alarms | dil_1_32 | 5/188 (2.7%) | 183 | 5/901 (0.6%) | 50.0% |
| 1% false alarms | dil_1_32 fitted | 31/188 (16.5%) | 157 | 9/901 (1.0%) | 77.5% |
| 5% false alarms | Supervised CNN | 106/188 (56.4%) | 82 | 50/901 (5.5%) | 67.9% |
| 5% false alarms | dil_1_32 | 29/188 (15.4%) | 159 | 37/901 (4.1%) | 43.9% |
| 5% false alarms | dil_1_32 fitted | 123/188 (65.4%) | 65 | 43/901 (4.8%) | 74.1% |
| CNN 50% line | Supervised CNN | 150/188 (79.8%) | 38 | 105/901 (11.7%) | 58.8% |
| CNN 50% line | dil_1_32 | 53/188 (28.2%) | 135 | 102/901 (11.3%) | 34.2% |
| CNN 50% line | dil_1_32 fitted | 139/188 (73.9%) | 49 | 78/901 (8.7%) | 64.1% |

### What the 2-hour group shows

- **The autoencoder that rebuilds best is not the one that detects best.** `latent32` has the lowest rebuild error by a wide margin but is 4th at detection. `dil_1_32` is 4th at rebuilding and 1st at detection.
- **Among autoencoders, the detection order is `dil_1_32`, `width32`, `base`, `latent32`, then a cluster of three at ~0.604, then `latent8`.** The top four are 0.65–0.68 hand-checked PR-AUC. Only one seed each, so close neighbours may swap on a rerun.
- **Most autoencoders were still improving at 2 h.** 6 of 8 reached their best rebuild after 90+ minutes.
- **Labels help far more than any autoencoder setting.** On the same test players, the supervised CNN catches 2.8–7.2× as many cheaters as `dil_1_32` at the same false-alarm rate (150 vs 53, 106 vs 29, 36 vs 5).
- **The Supervised CNN ties the simple baseline** on every measure. It has not yet shown that reading the aim over time adds anything beyond per-player averages.
- **The Supervised CNN is limited by data, not time.** It peaked at 1.3 minutes of the 2 h.
- **dil_1_32 fitted ranks best on every measure in the ranking table, but its yes / no answers are mixed.** Hand-checked PR-AUC is 0.894, against 0.836 for the Supervised CNN and 0.829 for the simple baseline. The PR-AUC intervals still overlap and there is one seed, so this is not yet a clear win. Recall at 1% FPR draws its line on test itself. With the line fixed on val first, at 1% false alarms it catches fewer cheaters than the Supervised CNN (31 vs 36) and accuses fewer legit players (9 vs 14); at 5% it is better on both (123 vs 106 caught, 43 vs 50 accused).

## 7. 6-hour budget: Transformer autoencoder with context channels

One run, `tf_ctx` (config `configs/transformer/tf_ctx.yaml`): the Transformer autoencoder of `transformer_report.md` §2, given 8 more channels per tick about the moment from the killer's view (victim in view, time in view, footsteps heard, shot heard, kill through a wall, kill through smoke, killer flashed, weapon spread). It reads 17 channels and rebuilds the 9 of §1; its loss and cheater score are the rebuild error on those 9. Budget 6 hours, stopping after 30 minutes without a lower val MSE. Trained on one NVIDIA V100-SXM2-32GB of the VU MIF HPC, Python 3.13.3, PyTorch 2.11.0 + CUDA 12.6.

| Run | Params | Epochs | Training time | Best val MSE | Best epoch | Minutes to best | Stopped |
|---|---|---|---|---|---|---|---|
| `tf_ctx` | 204,057 | 447 | 3:48:21 | 0.00988 | 388 | 198.2 | 30 min without improvement |

**Detecting CS2CD cheaters** (all 795 matches, never trained on):

| Run | PR-AUC, hand-checked | ROC-AUC, hand-checked | Recall at 1% FPR, hand-checked | PR-AUC, all | ROC-AUC, all | Cheaters flagged | Legit flagged, all |
|---|---|---|---|---|---|---|---|
| Random guessing | 0.4762 | 0.5000 | 0.0100 | 0.1765 | 0.5000 | | |
| `tf_ctx` | 0.5740 | 0.5670 | 0.0782 | 0.2414 | 0.5517 | 6.5% | 1.3% |

No other run in this report has this length. Its comparison with the 2-hour Transformer autoencoder is in `transformer_report.md` §2.

## 8. Limits

- One seed per run; the spread between reruns is unknown.
- Splits are by match only. Neither dataset links a person across matches, so the same player can be in train and val / test.
- In CS2CD, unreviewed matches count as all legit. Some of those players are probably cheaters, so the *All* numbers are a pessimistic bound.
- The autoencoders' CS2CD detection (sections 5 and 6a) uses all 795 CS2CD matches. The supervised CNN's uses the 119-match test split. The `dil_1_32` autoencoder is scored on both: hand-checked PR-AUC 0.6816 on all matches, 0.6768 on the test split.
- The 4-minute raw runs and the 2-hour scaled runs differ in both training time and scaling, so the report does not compare their detection.

## Sources

| Numbers | Source |
|---|---|
| 30-minute runs | `runs/20261120-165434_cnn_ae/metrics.jsonl`; `pilot_30min_report.md` |
| 4-minute runs: rebuild | `python -m eval.summarise_run runs/20261123-0*` (`best.pt` on CSDS val); share left = per-channel val MSE ÷ CSDS train variance from `runs/20261120-174513_base/norm_stats.json` |
| 4-minute runs: detection | `runs/20261123-0*/cs2cd_check.jsonl` (`python -m eval.cs2cd_check --windows Scraper/kaggle/CS2CD/windows/kill_5s1s runs/20261123-0*`) |
| 4-minute supervised CNN | `runs/20261123-005226_cnn_mil/metrics.jsonl`, `test_eval.jsonl` (`python -m eval.mil_eval runs/20261123-005226_cnn_mil --ae-run runs/20261123-003102_dil_1_32`) |
| Scaled, first 4 minutes | lowest `val_loss` with `elapsed_s` ≤ 240 in each 2-hour run's `metrics.jsonl` |
| 2-hour autoencoders | `test1_report.md`, `cs2cd_check_report.md`, each run's `metrics.jsonl` and `cs2cd_check.jsonl` |
| Supervised CNN | `runs/20261122-210637_cnn_mil/metrics.jsonl`, `test_eval.jsonl`, `test_cutoffs.jsonl`; `cs2cd_cnn_report.md` |
| dil_1_32 fitted | `runs/20261125-163200_cnn_mil_ae_init/metrics.jsonl`, `test_eval.jsonl` (`python -m eval.mil_eval runs/20261125-163200_cnn_mil_ae_init --ae-run runs/20261122-095255_dil_1_32`), `test_cutoffs.jsonl` (`python -m eval.mil_cutoffs` with the same arguments) |
| 6-hour run | `runs/20261206-161033_tf_ctx/metrics.jsonl`, `cs2cd_check.jsonl`; commands in `transformer_report.md` §6 |
