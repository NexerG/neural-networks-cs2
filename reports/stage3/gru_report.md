# GRU models: autoencoder, supervised, and supervised from the autoencoder

**Status:** GRU runs of 2026-12-01 · **Seed:** 0 for all · **Hardware:** NVIDIA RTX 3080 (10 GB), Python 3.13.3, PyTorch 2.11.0 + CUDA 12.8 · **Commit:** GRU code not yet committed (base `b1510e2`)

The GRU counterparts of the CNN models in `training_runs_report.md` §6. Data, windows, channels, splits and measures are the same as there (§1 and §3 of that report). The CNN rows below are copied from the same run files for comparison; every model here had a 2-hour budget.

## 1. The three models

| Model | Task | Sees cheater labels | CNN counterpart |
|---|---|---|---|
| GRU autoencoder (`gru_base`) | rebuild each CSDS window from a squeezed code | no | `base` (same code size, about the same parameter count); `dil_1_32` is the CNN autoencoder that was fitted |
| Supervised GRU (`gru_mil`) | say whether a CS2CD player-match is a cheater | yes | Supervised CNN |
| GRU fitted (`gru_mil_ae_init`) | as Supervised GRU, but its GRU layers start from the GRU autoencoder's trained encoder | yes | dil_1_32 fitted |

**GRU layers.** A GRU reads the window one tick at a time, start to end, and carries a memory of 96 numbers forward. Both GRU models read forward only; the CNN filters look both ways.

| | GRU autoencoder | Supervised GRU / GRU fitted |
|---|---|---|
| Layers | GRU encoder (9 channels → 96, 2 layers) → its outputs averaged over each 8-tick block → 16 numbers per block → GRU decoder (2 layers) → 9 channels | the same GRU encoder (no squeeze) → average of its 384 outputs per window → attention over the player's windows → one output |
| Code size | 48 blocks × 16 = 768 numbers per window, as CNN `base` | |
| Decoder input | only the code, never the real ticks | |
| Training loss | squared rebuild error (MSE) | cross-entropy on the yes/no label, cheaters weighted 4.69× |
| Cheater score | mean rebuild error over the player's windows | the model's output |
| Optimiser, batch | Adam lr 1e-3, 256 windows | Adam lr 1e-3, 32 bags |
| Code | `models/gru_ae.py`, `train/train_ae.py` | `models/gru_mil.py`, `train/train_mil.py` |

## 2. GRU autoencoder

Config `configs/gru/gru_base.yaml`.

**Rebuilding CSDS val:**

| Run | Params | Best val MSE | Best epoch | Minutes to best |
|---|---|---|---|---|
| `gru_base` | 202,489 | 0.00453 | 671 | 75.9 |
| `base` (CNN) | 202,009 | 0.00231 | 581 | 42.9 |
| `dil_1_32` (CNN) | 251,417 | 0.00197 | 1,110 | 107.8 |

**Detecting CS2CD cheaters** (all 795 matches, never trained on):

| Run | PR-AUC, hand-checked | ROC-AUC, hand-checked | Recall at 1% FPR, hand-checked | PR-AUC, all | ROC-AUC, all | Cheaters flagged | Legit flagged, all |
|---|---|---|---|---|---|---|---|
| Random guessing | 0.4762 | 0.5000 | 0.0100 | 0.1765 | 0.5000 | | |
| `dil_1_32` (CNN) | 0.6816 | 0.6636 | 0.1087 | 0.3296 | 0.6317 | 10.3% | 1.8% |
| `base` (CNN) | 0.6576 | 0.6453 | 0.0782 | 0.3036 | 0.6121 | 7.6% | 1.5% |
| `gru_base` | 0.6188 | 0.6023 | 0.0876 | 0.2689 | 0.5697 | 7.2% | 1.3% |

*Flagged* = score above the 99th percentile of CSDS val players.

## 3. Supervised GRU and GRU fitted on CS2CD

| Run | Settings | Scaling | Params | Epochs | Best epoch (time) | Best val PR-AUC |
|---|---|---|---|---|---|---|
| Supervised GRU (`gru_mil`) | GRU hidden 96, 2 layers, attention size 64, lr 1e-3, 32 bags per batch; stops after 30 min without a better val PR-AUC | scaled with CS2CD train | 93,058 | 689 (stopped at 32 min) | 43 (2.0 min) | 0.7559 |
| GRU fitted (`gru_mil_ae_init`) | as Supervised GRU, but the GRU layers start from the GRU autoencoder's trained encoder | scaled with CSDS train (the GRU autoencoder's) | 93,058 | 1,023 (stopped at 48 min) | 390 (17.8 min) | 0.7056 |
| Supervised CNN (`cnn_mil`) | width 64, dilations [1, 2, 4, 8, 16, 32], attention size 64, lr 1e-3, 32 bags per batch | scaled with CS2CD train | 129,538 | 1,277 (2 h) | 9 (1.3 min) | 0.7179 |
| dil_1_32 fitted (`cnn_mil_ae_init`) | as Supervised CNN, encoder from `dil_1_32`; stops after 30 min without a better val PR-AUC | scaled with CSDS train | 129,538 | 368 (stopped at 32 min) | 22 (2.0 min) | 0.7246 |

The Supervised GRU memorises its training player-matches as the CNN does: train loss falls to 0.0008 and val PR-AUC settles near 0.67 (median of the last 100 epochs). GRU fitted starts lower (val PR-AUC 0.569 after epoch 1, against 0.693 for the Supervised GRU), memorises more slowly (lowest train loss 0.0092) and settles near 0.59.

**Test split, same 1,089 player-matches for every model.** The simple baseline is logistic regression on each player's per-channel average and spread, fitted on CS2CD train.

| Model | Matches | PR-AUC | PR-AUC 95% CI | ROC-AUC | Precision@50 | Precision@100 | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|
| Random guessing | Hand-checked | 0.4653 | | 0.5000 | 0.4653 | 0.4653 | 0.0100 |
| Supervised GRU | Hand-checked | 0.8984 | 0.831–0.948 | 0.9083 | 0.94 | 0.95 | 0.1862 |
| dil_1_32 fitted | Hand-checked | 0.8944 | 0.839–0.934 | 0.8888 | 1.00 | 0.96 | 0.3830 |
| GRU fitted | Hand-checked | 0.8531 | 0.782–0.907 | 0.8460 | 0.98 | 0.93 | 0.3191 |
| Supervised CNN | Hand-checked | 0.8363 | 0.763–0.894 | 0.8565 | 0.94 | 0.88 | 0.1596 |
| Simple baseline | Hand-checked | 0.8293 | 0.757–0.893 | 0.8568 | 0.92 | 0.87 | 0.1755 |
| dil_1_32 | Hand-checked | 0.6768 | 0.594–0.758 | 0.6658 | 0.82 | 0.70 | 0.1436 |
| GRU autoencoder | Hand-checked | 0.6365 | 0.557–0.716 | 0.6304 | 0.80 | 0.63 | 0.1117 |
| Random guessing | All | 0.1726 | | 0.5000 | 0.1726 | 0.1726 | 0.0100 |
| Supervised GRU | All | 0.7109 | 0.596–0.825 | 0.9214 | 0.76 | 0.80 | 0.1702 |
| dil_1_32 fitted | All | 0.6849 | 0.564–0.805 | 0.9045 | 0.78 | 0.78 | 0.1915 |
| GRU fitted | All | 0.6378 | 0.523–0.758 | 0.8831 | 0.74 | 0.76 | 0.1702 |
| Simple baseline | All | 0.6356 | 0.513–0.749 | 0.8969 | 0.72 | 0.72 | 0.1223 |
| Supervised CNN | All | 0.6293 | 0.505–0.750 | 0.8917 | 0.72 | 0.71 | 0.0957 |
| dil_1_32 | All | 0.2991 | 0.209–0.412 | 0.6222 | 0.50 | 0.40 | 0.0479 |
| GRU autoencoder | All | 0.2705 | 0.192–0.368 | 0.5896 | 0.46 | 0.40 | 0.0638 |

**Yes / no answers on the test split** (all 119 matches: 188 cheaters, 901 legit). Each line was fixed on val before test was scored; *1% / 5% false alarms* = the line that flags that share of val legit players. The 50% rule uses each supervised model's own 50% line, which flags 10.5% of val legit players for the Supervised GRU, 12.6% for GRU fitted, 11.9% for the Supervised CNN and 7.7% for dil_1_32 fitted. Each autoencoder gets the line that flags the same share as its supervised model: the GRU autoencoder as the Supervised GRU (10.4%), `dil_1_32` as the Supervised CNN (11.8%).

| Cut-off rule | Model | Cheaters caught | Cheaters missed | Legit wrongly accused | Real cheaters among "yes" |
|---|---|---|---|---|---|
| 1% false alarms | Supervised GRU | 49/188 (26.1%) | 139 | 14/901 (1.6%) | 77.8% |
| 1% false alarms | GRU fitted | 43/188 (22.9%) | 145 | 15/901 (1.7%) | 74.1% |
| 1% false alarms | GRU autoencoder | 2/188 (1.1%) | 186 | 4/901 (0.4%) | 33.3% |
| 1% false alarms | Supervised CNN | 36/188 (19.1%) | 152 | 14/901 (1.6%) | 72.0% |
| 1% false alarms | dil_1_32 fitted | 31/188 (16.5%) | 157 | 9/901 (1.0%) | 77.5% |
| 1% false alarms | dil_1_32 | 5/188 (2.7%) | 183 | 5/901 (0.6%) | 50.0% |
| 5% false alarms | Supervised GRU | 115/188 (61.2%) | 73 | 35/901 (3.9%) | 76.7% |
| 5% false alarms | GRU fitted | 120/188 (63.8%) | 68 | 51/901 (5.7%) | 70.2% |
| 5% false alarms | GRU autoencoder | 28/188 (14.9%) | 160 | 33/901 (3.7%) | 45.9% |
| 5% false alarms | Supervised CNN | 106/188 (56.4%) | 82 | 50/901 (5.5%) | 67.9% |
| 5% false alarms | dil_1_32 fitted | 123/188 (65.4%) | 65 | 43/901 (4.8%) | 74.1% |
| 5% false alarms | dil_1_32 | 29/188 (15.4%) | 159 | 37/901 (4.1%) | 43.9% |
| 50% line | Supervised GRU | 158/188 (84.0%) | 30 | 99/901 (11.0%) | 61.5% |
| 50% line | GRU fitted | 146/188 (77.7%) | 42 | 138/901 (15.3%) | 51.4% |
| 50% line | GRU autoencoder | 43/188 (22.9%) | 145 | 86/901 (9.5%) | 33.3% |
| 50% line | Supervised CNN | 150/188 (79.8%) | 38 | 105/901 (11.7%) | 58.8% |
| 50% line | dil_1_32 fitted | 139/188 (73.9%) | 49 | 78/901 (8.7%) | 64.1% |
| 50% line | dil_1_32 | 53/188 (28.2%) | 135 | 102/901 (11.3%) | 34.2% |

*Recall at 1% FPR* in the ranking table draws its line on test itself; the yes / no lines were fixed on val first, so the two do not match.

## 4. What it shows

- **The Supervised GRU ranks first on PR-AUC, but not clearly.** Hand-checked PR-AUC is 0.898, against 0.894 for dil_1_32 fitted, 0.836 for the Supervised CNN and 0.829 for the simple baseline. The intervals overlap and there is one seed each.
- **The Supervised GRU catches more cheaters than the Supervised CNN at every line, without accusing more legit players.** 49 vs 36 caught at 1% false alarms (14 accused each), 115 vs 106 at 5% (35 vs 50 accused). Against dil_1_32 fitted it is mixed: more caught at 1% (49 vs 31, but 14 vs 9 accused), fewer at 5% (115 vs 123, with 35 vs 43 accused).
- **Starting from the autoencoder helped the CNN but not the GRU.** GRU fitted is below the Supervised GRU on val (0.706 vs 0.756) and on test PR-AUC (0.853 vs 0.898 hand-checked). On hand-checked matches at 1% false alarms it accuses 1 of 216 legit players (Supervised GRU: 3), but catches 43 cheaters against 49.
- **The GRU autoencoder is a weaker autoencoder than the CNN ones.** Its rebuild error is about twice `base`'s (0.00453 vs 0.00231), and its CS2CD hand-checked PR-AUC (0.619) would place it 5th of the nine 2-hour autoencoders, between `latent32` (0.653) and `lr3e-4` (0.605). Its val MSE jumps sharply at times (to 0.44 early on and to 0.67 after its best epoch); the saved model is from its best epoch.
- **Labels help far more than the autoencoder.** On the same test players the Supervised GRU catches 3.7–24.5× as many cheaters as the GRU autoencoder at the same false-alarm rate (158 vs 43, 115 vs 28, 49 vs 2).
- **The Supervised GRU is limited by data, not time,** as the CNN is: it peaked at 2.0 minutes. It does this with 93,058 parameters against the CNN's 129,538.

## 5. Limits

- One seed per run; the spread between reruns is unknown.
- Splits are by match only. Neither dataset links a person across matches, so the same player can be in train and val / test.
- In CS2CD, unreviewed matches count as all legit. Some of those players are probably cheaters, so the *All* numbers are a pessimistic bound.
- GRU vs CNN changes the layer type and the reading direction together (forward only vs both ways). The supervised models also differ in size (93,058 vs 129,538 parameters), because the GRU's size is fixed by the GRU autoencoder.
- The 50% lines flag different shares of val legit players per model (7.7%–12.6%), so that row compares models at slightly different false-alarm rates.
- The autoencoders' CS2CD detection in §2 uses all 795 CS2CD matches; §3 uses the 119-match test split.

## 6. Sources

| Numbers | Source |
|---|---|
| GRU autoencoder | `runs/20261201-141521_gru_base/metrics.jsonl`, `cs2cd_check.jsonl` (`python -m eval.cs2cd_check --windows Scraper/kaggle/CS2CD/windows/kill_5s1s runs/20261201-141521_gru_base`); `python -m eval.summarise_run runs/20261201-141521_gru_base` |
| CNN autoencoders | `runs/20261120-174513_base/`, `runs/20261122-095255_dil_1_32/` `metrics.jsonl`, `cs2cd_check.jsonl`; 9-run ranking in `training_runs_report.md` §6a |
| Supervised GRU | `runs/20261201-162513_gru_mil/metrics.jsonl`, `test_eval.jsonl` (`python -m eval.mil_eval runs/20261201-162513_gru_mil --ae-run runs/20261201-141521_gru_base`), `test_cutoffs.jsonl` (`python -m eval.mil_cutoffs` with the same arguments) |
| GRU fitted | `runs/20261201-165725_gru_mil_ae_init/metrics.jsonl`, `test_eval.jsonl`, `test_cutoffs.jsonl` (same commands, run `20261201-165725_gru_mil_ae_init`) |
| Supervised CNN | `runs/20261122-210637_cnn_mil/metrics.jsonl`, `test_eval.jsonl`, `test_cutoffs.jsonl` (`--ae-run runs/20261122-095255_dil_1_32`) |
| dil_1_32 fitted | `runs/20261125-163200_cnn_mil_ae_init/metrics.jsonl`, `test_eval.jsonl`, `test_cutoffs.jsonl` (`--ae-run runs/20261122-095255_dil_1_32`) |
| Simple baseline, autoencoder test rows | the `logreg` and `ae_*` rows of each supervised run's `test_eval.jsonl` |
