# Transformer models: autoencoder, supervised, and supervised from the autoencoder

**Status:** Transformer runs of 2026-12-01, 2026-12-02 and 2026-12-06 · **Seed:** 0 for all · **Hardware:** NVIDIA RTX 3080 (10 GB), Python 3.13.3, PyTorch 2.11.0 + CUDA 12.8; `tf_ctx` and `tf_mil_ctx_ae_init` on one NVIDIA V100-SXM2-32GB of the VU MIF HPC, Python 3.13.3, PyTorch 2.11.0 + CUDA 12.6 · **Commit:** Transformer code not yet committed (base `b1510e2`); `tf_ctx` code at `91210c3`, `tf_mil_ctx_ae_init` at `6930086`

The Transformer counterparts of the CNN models in `training_runs_report.md` §6 and the GRU models in `gru_report.md`. Data, windows, channels, splits and measures are the same as there (§1 and §3 of `training_runs_report.md`). Every model here had a 2-hour budget, except `tf_ctx` in §2 (6 hours).

Each Transformer is compared with the best CNN and the best GRU of the same kind, picked on each table's own measure: lowest val MSE for rebuilding (`latent32` among the CNNs), highest CS2CD hand-checked PR-AUC for detecting (`dil_1_32`), highest val PR-AUC for the supervised models (dil_1_32 fitted among the CNNs, the Supervised GRU among the GRUs; the same two are also the best of their kind on test). There is one GRU autoencoder, so it is the GRU row in both autoencoder tables. Their rows are copied from the same run files.

## 1. The three models

| Model | Task | Sees cheater labels | Best CNN and GRU compared |
|---|---|---|---|
| Transformer autoencoder (`tf_base`) | rebuild each CSDS window from a squeezed code | no | `latent32` (rebuilding), `dil_1_32` (detecting), GRU autoencoder |
| Supervised Transformer (`tf_mil`) | say whether a CS2CD player-match is a cheater | yes | dil_1_32 fitted, Supervised GRU |
| Transformer fitted (`tf_mil_ae_init`) | as Supervised Transformer, but its Transformer layers start from the Transformer autoencoder's trained encoder | yes | dil_1_32 fitted, Supervised GRU |

**Transformer layers.** Each tick is turned into 64 numbers, and a fixed sine/cosine code for its position in the window is added. Each Transformer layer then lets every tick look at all 384 ticks of the window, earlier and later, and mix in what it finds (4 heads, i.e. 4 separate ways of looking). Like the CNN, and unlike the forward-only GRU, it reads both ways.

| | Transformer autoencoder | Supervised Transformer / Transformer fitted |
|---|---|---|
| Layers | 9 channels → 64 per tick + position code → 2 Transformer layers (4 heads, feed-forward 256) → outputs averaged over each 8-tick block → 16 numbers per block → back to 64, repeated for the 8 ticks of the block + position code → 2 Transformer layers → 9 channels | the same encoder (no squeeze) → average of its 384 outputs per window → attention over the player's windows → one output |
| Code size | 48 blocks × 16 = 768 numbers per window, as CNN `base` and the GRU autoencoder | |
| Decoder input | only the code, never the real ticks | |
| Params | 203,545 | 105,026 |
| Training loss | squared rebuild error (MSE) | cross-entropy on the yes/no label, cheaters weighted 4.69× |
| Cheater score | mean rebuild error over the player's windows | the model's output |
| Optimiser, batch | Adam lr 1e-3, 256 windows | Adam lr 1e-3, 32 bags |
| Code | `models/tf_ae.py`, `train/train_ae.py` | `models/tf_mil.py`, `train/train_mil.py` |

## 2. Transformer autoencoder

Config `configs/transformer/tf_base.yaml`.

**Rebuilding CSDS val:**

| Run | Params | Epochs | Best val MSE | Best epoch | Minutes to best |
|---|---|---|---|---|---|
| Transformer autoencoder (`tf_base`) | 203,545 | 186 | 0.01671 | 170 | 110.2 |
| GRU autoencoder (`gru_base`) | 202,489 | 937 | 0.00453 | 671 | 75.9 |
| `latent32` (CNN) | 204,073 | 1,572 | 0.00059 | 1,535 | 117.1 |

Ranked by best val MSE, the Transformer autoencoder is 9th of the ten 2-hour autoencoders (eight CNNs, the GRU, the Transformer), ahead of only `latent8` (0.02502). It was still improving when the 2 hours ran out: its best epoch is 170 of 186, and its lowest val MSE fell in every half hour (0.0266 at 30–60 min, 0.0200 at 60–90 min, 0.0167 at 90–120 min).

**Detecting CS2CD cheaters** (all 795 matches, never trained on):

| Run | PR-AUC, hand-checked | ROC-AUC, hand-checked | Recall at 1% FPR, hand-checked | PR-AUC, all | ROC-AUC, all | Cheaters flagged | Legit flagged, all |
|---|---|---|---|---|---|---|---|
| Random guessing | 0.4762 | 0.5000 | 0.0100 | 0.1765 | 0.5000 | | |
| `dil_1_32` (CNN) | 0.6816 | 0.6636 | 0.1087 | 0.3296 | 0.6317 | 10.3% | 1.8% |
| GRU autoencoder (`gru_base`) | 0.6188 | 0.6023 | 0.0876 | 0.2689 | 0.5697 | 7.2% | 1.3% |
| Transformer autoencoder (`tf_base`) | 0.5531 | 0.5377 | 0.0672 | 0.2250 | 0.5158 | 6.1% | 1.1% |

*Flagged* = score above the 99th percentile of CSDS val players. On hand-checked PR-AUC the Transformer autoencoder is last of the ten 2-hour autoencoders, below `latent8` (0.5671).

### Transformer autoencoder with context channels (`tf_ctx`)

Config `configs/transformer/tf_ctx.yaml`: the same Transformer autoencoder, but each tick carries 8 more channels about the moment, seen from the killer. It reads 17 channels and rebuilds only the original 9; its training loss and cheater score are the rebuild error on those 9, as for `tf_base`. The windows are the same kills (shards `kill_5s1s_ctx`, whose first 9 channels are identical to `kill_5s1s`).

| Channel | Meaning |
|---|---|
| `vic_in_view` | 1 while the victim is spotted on the radar and on the killer's 16:9 screen |
| `vic_view_s` | seconds since the victim came into view; 0 while out of view |
| `vic_steps_heard` | 1 while the victim runs within footstep hearing range of the killer (1,100 units) |
| `vic_shot_heard` | 1 from the victim's first shot the killer could hear to the end of the window |
| `wall_kill` | 1 if the killing shot went through a wall |
| `smoke_kill` | 1 if the killing shot went through smoke |
| `att_flashed` | 1 while the killer is flashed |
| `shot_spread` | the killer's weapon inaccuracy on each shot tick, 0 elsewhere |

Hearing ranges and screen size come from CS2's own game files; full definitions and checks are in `Docs/ClaudeMemory/Decisions/context-channels.md`.

Budget 6 hours, stopping early after 30 minutes without a lower val MSE. It trained on one V100 of the VU MIF HPC (Slurm job 260242) and stopped on the 30-minute rule after 3 h 48 min and 447 epochs; the saved model is from epoch 388.

**Rebuilding CSDS val** (the 9 original channels):

| Run | Channels in | Params | Epochs | Best val MSE | Best epoch | Minutes to best |
|---|---|---|---|---|---|---|
| Transformer autoencoder (`tf_base`) | 9 | 203,545 | 186 | 0.01671 | 170 | 110.2 |
| With context channels (`tf_ctx`), first 2 h | 17 | 204,057 | 235 | 0.01350 | 234 | 119.6 |
| With context channels (`tf_ctx`), full run | 17 | 204,057 | 447 | 0.00988 | 388 | 198.2 |

The first-2-h row is the lowest val MSE `tf_ctx` reached within `tf_base`'s training time (2 h 0 min 23 s). No model was saved at that point, so the detection table below uses the full run.

Val MSE per channel of the saved models:

| Channel | `tf_base` | `tf_ctx` |
|---|---|---|
| `d_yaw` | 0.01509 | 0.01021 |
| `d_pitch` | 0.04306 | 0.02304 |
| `ang_speed` | 0.00445 | 0.00254 |
| `ang_accel` | 0.01570 | 0.00831 |
| `ang_jerk` | 0.01897 | 0.01044 |
| `xhair_err` | 0.00226 | 0.00177 |
| `d_xhair_err` | 0.02935 | 0.01966 |
| `firing` | 0.00748 | 0.00198 |
| `speed_2d` | 0.01403 | 0.01099 |

**Detecting CS2CD cheaters** (all 795 matches, never trained on; CS2CD shards with the same 8 channels):

| Run | PR-AUC, hand-checked | ROC-AUC, hand-checked | Recall at 1% FPR, hand-checked | PR-AUC, all | ROC-AUC, all | Cheaters flagged | Legit flagged, all |
|---|---|---|---|---|---|---|---|
| Random guessing | 0.4762 | 0.5000 | 0.0100 | 0.1765 | 0.5000 | | |
| With context channels (`tf_ctx`) | 0.5740 | 0.5670 | 0.0782 | 0.2414 | 0.5517 | 6.5% | 1.3% |
| Transformer autoencoder (`tf_base`) | 0.5531 | 0.5377 | 0.0672 | 0.2250 | 0.5158 | 6.1% | 1.1% |

Next to the 2-hour autoencoders, `tf_ctx`'s hand-checked PR-AUC is above `tf_base` and `latent8` (0.5671) and below the other eight (the lowest of them `dil_1_2`, 0.6043; the GRU autoencoder 0.6188).

## 3. Supervised Transformer and Transformer fitted on CS2CD

| Run | Settings | Scaling | Params | Epochs | Best epoch (time) | Best val PR-AUC |
|---|---|---|---|---|---|---|
| Supervised Transformer (`tf_mil`) | d_model 64, 4 heads, feed-forward 256, 2 layers, attention size 64, lr 1e-3, 32 bags per batch; stops after 30 min without a better val PR-AUC | scaled with CS2CD train | 105,026 | 152 (stopped at 32.5 min) | 11 (2.4 min) | 0.7519 |
| Transformer fitted (`tf_mil_ae_init`) | as Supervised Transformer, but the Transformer layers start from the Transformer autoencoder's trained encoder | scaled with CSDS train (the Transformer autoencoder's) | 105,026 | 147 (stopped at 33.8 min) | 16 (3.8 min) | 0.7566 |
| Transformer fitted, context channels (`tf_mil_ctx_ae_init`) | as Transformer fitted, but with the 17 channels of §2 in, and the Transformer layers start from `tf_ctx`'s trained encoder; trained on a V100 of the VU MIF HPC (Slurm job 260298) | scaled with CSDS train (`tf_ctx`'s) | 105,538 | 173 (stopped at 32.5 min) | 13 (2.5 min) | 0.7332 |
| Supervised GRU (`gru_mil`) | GRU hidden 96, 2 layers, attention size 64, lr 1e-3, 32 bags per batch; same stop | scaled with CS2CD train | 93,058 | 689 (stopped at 32 min) | 43 (2.0 min) | 0.7559 |
| dil_1_32 fitted (`cnn_mil_ae_init`) | width 64, dilations [1, 2, 4, 8, 16, 32], attention size 64, lr 1e-3, 32 bags per batch, encoder from `dil_1_32`; same stop | scaled with CSDS train | 129,538 | 368 (stopped at 32 min) | 22 (2.0 min) | 0.7246 |

Both Transformers memorise their training player-matches, as the CNN and GRU do. The Supervised Transformer starts at val PR-AUC 0.694 after epoch 1, peaks at 0.752 and settles near 0.70 (median of the last 100 epochs 0.695) while its train loss falls to 0.000003. Transformer fitted starts at 0.700, peaks at 0.757 and settles lower, near 0.65 (0.652), with train loss 0.00008. Transformer fitted, context channels goes 0.692 → 0.733 → 0.654, with train loss 0.00003. For comparison, the Supervised GRU goes 0.693 → 0.756 → 0.666 and dil_1_32 fitted 0.690 → 0.725 → 0.599.

**Test split, same 1,089 player-matches for every model.** The simple baseline is logistic regression on each player's per-channel average and spread, fitted on CS2CD train. *Simple baseline, 17 channels* is the same on the 17 channels of §2.

| Model | Matches | PR-AUC | PR-AUC 95% CI | ROC-AUC | Precision@50 | Precision@100 | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|
| Random guessing | Hand-checked | 0.4653 | | 0.5000 | 0.4653 | 0.4653 | 0.0100 |
| Transformer fitted, context channels | Hand-checked | 0.9306 | 0.882–0.963 | 0.9261 | 1.00 | 0.97 | 0.5160 |
| Simple baseline, 17 channels | Hand-checked | 0.9258 | 0.877–0.960 | 0.9202 | 1.00 | 0.98 | 0.5904 |
| Transformer fitted | Hand-checked | 0.9019 | 0.849–0.940 | 0.8941 | 1.00 | 0.96 | 0.4309 |
| Supervised GRU | Hand-checked | 0.8984 | 0.831–0.948 | 0.9083 | 0.94 | 0.95 | 0.1862 |
| dil_1_32 fitted | Hand-checked | 0.8944 | 0.839–0.934 | 0.8888 | 1.00 | 0.96 | 0.3830 |
| Supervised Transformer | Hand-checked | 0.8942 | 0.838–0.934 | 0.8829 | 1.00 | 0.97 | 0.5106 |
| Simple baseline | Hand-checked | 0.8293 | 0.757–0.893 | 0.8568 | 0.92 | 0.87 | 0.1755 |
| dil_1_32 | Hand-checked | 0.6768 | 0.594–0.758 | 0.6658 | 0.82 | 0.70 | 0.1436 |
| GRU autoencoder | Hand-checked | 0.6365 | 0.557–0.716 | 0.6304 | 0.80 | 0.63 | 0.1117 |
| Transformer autoencoder, context channels | Hand-checked | 0.5888 | 0.508–0.673 | 0.5967 | 0.66 | 0.56 | 0.0851 |
| Transformer autoencoder | Hand-checked | 0.5682 | 0.487–0.659 | 0.5730 | 0.64 | 0.55 | 0.0851 |
| Random guessing | All | 0.1726 | | 0.5000 | 0.1726 | 0.1726 | 0.0100 |
| Simple baseline, 17 channels | All | 0.7706 | 0.653–0.863 | 0.9281 | 0.84 | 0.84 | 0.2926 |
| Transformer fitted, context channels | All | 0.7356 | 0.606–0.863 | 0.9347 | 0.82 | 0.84 | 0.3883 |
| Transformer fitted | All | 0.7118 | 0.584–0.824 | 0.9093 | 0.86 | 0.81 | 0.3085 |
| Supervised GRU | All | 0.7109 | 0.596–0.825 | 0.9214 | 0.76 | 0.80 | 0.1702 |
| Supervised Transformer | All | 0.7085 | 0.592–0.821 | 0.9053 | 0.86 | 0.82 | 0.2500 |
| dil_1_32 fitted | All | 0.6849 | 0.564–0.805 | 0.9045 | 0.78 | 0.78 | 0.1915 |
| Simple baseline | All | 0.6356 | 0.513–0.749 | 0.8969 | 0.72 | 0.72 | 0.1223 |
| dil_1_32 | All | 0.2991 | 0.209–0.412 | 0.6222 | 0.50 | 0.40 | 0.0479 |
| GRU autoencoder | All | 0.2705 | 0.192–0.368 | 0.5896 | 0.46 | 0.40 | 0.0638 |
| Transformer autoencoder, context channels | All | 0.2415 | 0.171–0.333 | 0.5675 | 0.42 | 0.29 | 0.0426 |
| Transformer autoencoder | All | 0.2233 | 0.157–0.310 | 0.5404 | 0.36 | 0.29 | 0.0426 |

**Yes / no answers on the test split** (all 119 matches: 188 cheaters, 901 legit). Each line was fixed on val before test was scored; *1% / 5% false alarms* = the line that flags that share of val legit players. The 50% rule uses each supervised model's own 50% line, which flags 8.5% of val legit players for the Supervised Transformer, 11.7% for Transformer fitted, 14.8% for Transformer fitted, context channels, 10.5% for the Supervised GRU and 7.7% for dil_1_32 fitted. Each autoencoder gets the line that flags the same share as the supervised model it is paired with: the Transformer autoencoder as the Supervised Transformer (8.4%), the Transformer autoencoder, context channels as Transformer fitted, context channels (14.7%), the GRU autoencoder as the Supervised GRU (10.4%), `dil_1_32` as dil_1_32 fitted (7.6%).

| Cut-off rule | Model | Cheaters caught | Cheaters missed | Legit wrongly accused | Real cheaters among "yes" |
|---|---|---|---|---|---|
| 1% false alarms | Supervised Transformer | 43/188 (22.9%) | 145 | 8/901 (0.9%) | 84.3% |
| 1% false alarms | Transformer fitted | 34/188 (18.1%) | 154 | 7/901 (0.8%) | 82.9% |
| 1% false alarms | Transformer autoencoder | 2/188 (1.1%) | 186 | 4/901 (0.4%) | 33.3% |
| 1% false alarms | Transformer fitted, context channels | 29/188 (15.4%) | 159 | 8/901 (0.9%) | 78.4% |
| 1% false alarms | Transformer autoencoder, context channels | 2/188 (1.1%) | 186 | 4/901 (0.4%) | 33.3% |
| 1% false alarms | Supervised GRU | 49/188 (26.1%) | 139 | 14/901 (1.6%) | 77.8% |
| 1% false alarms | dil_1_32 fitted | 31/188 (16.5%) | 157 | 9/901 (1.0%) | 77.5% |
| 1% false alarms | GRU autoencoder | 2/188 (1.1%) | 186 | 4/901 (0.4%) | 33.3% |
| 1% false alarms | dil_1_32 | 5/188 (2.7%) | 183 | 5/901 (0.6%) | 50.0% |
| 5% false alarms | Supervised Transformer | 108/188 (57.4%) | 80 | 30/901 (3.3%) | 78.3% |
| 5% false alarms | Transformer fitted | 123/188 (65.4%) | 65 | 42/901 (4.7%) | 74.5% |
| 5% false alarms | Transformer autoencoder | 19/188 (10.1%) | 169 | 35/901 (3.9%) | 35.2% |
| 5% false alarms | Transformer fitted, context channels | 112/188 (59.6%) | 76 | 27/901 (3.0%) | 80.6% |
| 5% false alarms | Transformer autoencoder, context channels | 21/188 (11.2%) | 167 | 34/901 (3.8%) | 38.2% |
| 5% false alarms | Supervised GRU | 115/188 (61.2%) | 73 | 35/901 (3.9%) | 76.7% |
| 5% false alarms | dil_1_32 fitted | 123/188 (65.4%) | 65 | 43/901 (4.8%) | 74.1% |
| 5% false alarms | GRU autoencoder | 28/188 (14.9%) | 160 | 33/901 (3.7%) | 45.9% |
| 5% false alarms | dil_1_32 | 29/188 (15.4%) | 159 | 37/901 (4.1%) | 43.9% |
| 50% line | Supervised Transformer | 135/188 (71.8%) | 53 | 71/901 (7.9%) | 65.5% |
| 50% line | Transformer fitted | 148/188 (78.7%) | 40 | 109/901 (12.1%) | 57.6% |
| 50% line | Transformer autoencoder | 29/188 (15.4%) | 159 | 71/901 (7.9%) | 29.0% |
| 50% line | Transformer fitted, context channels | 168/188 (89.4%) | 20 | 147/901 (16.3%) | 53.3% |
| 50% line | Transformer autoencoder, context channels | 41/188 (21.8%) | 147 | 122/901 (13.5%) | 25.2% |
| 50% line | Supervised GRU | 158/188 (84.0%) | 30 | 99/901 (11.0%) | 61.5% |
| 50% line | dil_1_32 fitted | 139/188 (73.9%) | 49 | 78/901 (8.7%) | 64.1% |
| 50% line | GRU autoencoder | 43/188 (22.9%) | 145 | 86/901 (9.5%) | 33.3% |
| 50% line | dil_1_32 | 40/188 (21.3%) | 148 | 50/901 (5.5%) | 44.4% |

*Recall at 1% FPR* in the ranking table draws its line on test itself; the yes / no lines were fixed on val first, so the two do not match.

**Autoencoders and fitted models side by side** (same lines and test players as above; GRU fitted from `gru_report.md`). Each line is the score that 1% or 5% of val legit players exceed, applied unchanged to test.

| Model | Kind | 1% line: rightly accused (cheaters caught) | 1% line: wrongly accused (legit flagged) | 1% line: share of accusations that are right | 5% line: rightly accused | 5% line: wrongly accused | 5% line: share right |
|---|---|---|---|---|---|---|---|
| dil_1_32 fitted | fitted | 31/188 (16.5%) | 9/901 (1.0%) | 77.5% | 123/188 (65.4%) | 43/901 (4.8%) | 74.1% |
| dil_1_32 | autoencoder | 5/188 (2.7%) | 5/901 (0.6%) | 50.0% | 29/188 (15.4%) | 37/901 (4.1%) | 43.9% |
| GRU fitted | fitted | 43/188 (22.9%) | 15/901 (1.7%) | 74.1% | 120/188 (63.8%) | 51/901 (5.7%) | 70.2% |
| GRU autoencoder | autoencoder | 2/188 (1.1%) | 4/901 (0.4%) | 33.3% | 28/188 (14.9%) | 33/901 (3.7%) | 45.9% |
| Transformer fitted | fitted | 34/188 (18.1%) | 7/901 (0.8%) | 82.9% | 123/188 (65.4%) | 42/901 (4.7%) | 74.5% |
| Transformer autoencoder | autoencoder | 2/188 (1.1%) | 4/901 (0.4%) | 33.3% | 19/188 (10.1%) | 35/901 (3.9%) | 35.2% |
| Transformer fitted, context channels | fitted | 29/188 (15.4%) | 8/901 (0.9%) | 78.4% | 112/188 (59.6%) | 27/901 (3.0%) | 80.6% |
| Transformer autoencoder, context channels | autoencoder | 2/188 (1.1%) | 4/901 (0.4%) | 33.3% | 21/188 (11.2%) | 34/901 (3.8%) | 38.2% |

Rightly accused counts the real cheaters above the line, so higher is better. Wrongly accused counts legit players above it, so lower is better; it lands near 1% or 5% of 901 (about 9 or 45) but drifts because the line was fixed on val. The share of accusations that are right is rightly accused divided by everyone accused, so higher is better; random guessing would give 188 ÷ 1,089 ≈ 17%. One model beats another at the same line only if it catches more cheaters without accusing more legit players. Moving from the 1% to the 5% line always buys more catches with more wrong accusations. Some players in the unreviewed matches are probably undetected cheaters, so the wrongly accused counts are a worst case; among the 216 hand-checked legit players, the 1% line accuses none for every model except GRU fitted (1).

## 4. What it shows

- **Transformer fitted ranks first on test PR-AUC, but not clearly.** Hand-checked PR-AUC is 0.902, against 0.898 for the Supervised GRU, 0.894 for dil_1_32 fitted, 0.894 for the Supervised Transformer and 0.829 for the simple baseline. All four supervised intervals overlap each other and the baseline's, and there is one seed each. On val it ties the Supervised GRU (0.757 vs 0.756).
- **At the strictest line the Supervised Transformer is the most precise.** It has the highest test recall at 1% FPR on hand-checked matches (0.511, against 0.431 for Transformer fitted, 0.383 for dil_1_32 fitted and 0.186 for the Supervised GRU). With the 1% line fixed on val it catches 43 cheaters and wrongly accuses 8 legit players (84.3% of its "yes" are cheaters); the Supervised GRU catches 49 and accuses 14 (77.8%), dil_1_32 fitted 31 and 9 (77.5%). None of the three Transformer models accuses a hand-checked legit player at that line (dil_1_32 fitted: 0; Supervised GRU: 3 of 216).
- **Starting from the autoencoder changed little for the Transformer.** Transformer fitted is a hair above the Supervised Transformer on val (0.757 vs 0.752) and test PR-AUC (0.902 vs 0.894 hand-checked), and starts at nearly the same val PR-AUC after epoch 1 (0.700 vs 0.694). At the lines it trades: fewer caught at 1% (34 vs 43), more caught at 5% (123 vs 108) with more accused (42 vs 30). Across the three families, the autoencoder start helped the CNN, hurt the GRU and roughly left the Transformer where it was.
- **The Transformer autoencoder is the weakest autoencoder.** Its rebuild error is 3.7× the GRU autoencoder's and 28× `latent32`'s (0.01671 vs 0.00453 and 0.00059). Its CS2CD hand-checked PR-AUC (0.553) is the lowest of the ten 2-hour autoencoders, 0.077 above random guessing; `dil_1_32` reaches 0.682. It was still improving when the 2 hours ran out, after 186 epochs, against 937 for the GRU autoencoder and 1,572 for `latent32`.
- **Context channels made the Transformer autoencoder rebuild better and detect slightly better.** With 8 more channels in, its best val MSE fell from 0.01671 to 0.01350 within the same 2 hours, and to 0.00988 in the full run. All 9 channels were rebuilt better, `firing` most of all (0.00748 → 0.00198). Hand-checked PR-AUC rose from 0.553 to 0.574 and PR-AUC on all matches from 0.225 to 0.241, still below the GRU autoencoder (0.619) and `dil_1_32` (0.682). As with the CNNs, a much lower rebuild error brought only a small detection gain. One seed each, and the run also trained longer, so the gain is not shown to come from the channels alone.
- **With the context channels, the simple baseline does as well as the best neural model.** Transformer fitted, context channels has the highest hand-checked test PR-AUC so far (0.931, against 0.902 for Transformer fitted), but the simple baseline on the same 17 channels reaches 0.926, and on all matches it is ahead (0.771 vs 0.736); their intervals overlap almost completely. On 9 channels the baseline had 0.829 and 0.636. So the gain comes from what the new channels measure, not from reading them over time. At the lines fixed on val, Transformer fitted, context channels catches fewer cheaters than Transformer fitted at 1% false alarms (29 vs 34, with 8 vs 7 legit accused) and is more precise at 5% (112 caught and 27 accused, against 123 and 42). Its 50% line flags 14.8% of val legit players, so that row is not comparable. On val it was below Transformer fitted (0.733 vs 0.757), so val alone would not have picked it.
- **Labels help far more than the autoencoder,** for the Transformer as for the CNN and GRU. On the same test players the Supervised Transformer catches 4.7–21.5× as many cheaters as the Transformer autoencoder at the same false-alarm rate (135 vs 29, 108 vs 19, 43 vs 2).
- **Both Transformers are limited by data, not time,** as the CNN and GRU are: they peak at 2.4 and 3.8 minutes and then memorise. They have 105,026 parameters, between the Supervised GRU's 93,058 and the CNN's 129,538.

## 5. Limits

- One seed per run; the spread between reruns is unknown. A Transformer rerun with the same seed is not bit-identical (the 4th decimal of val PR-AUC differed by epoch 4).
- Splits are by match only. Neither dataset links a person across matches, so the same player can be in train and val / test.
- In CS2CD, unreviewed matches count as all legit. Some of those players are probably cheaters, so the *All* numbers are a pessimistic bound.
- Transformer vs GRU vs CNN changes the layer type and the reading direction together (both ways for the Transformer and CNN, forward only for the GRU). The supervised models also differ in size (105,026 / 93,058 / 129,538 parameters), because each one's size is fixed by its autoencoder.
- The best CNN and GRU entries were picked per table. The detecting pick (`dil_1_32`) was made on CS2CD PR-AUC over all 795 matches, which include the test matches.
- The Transformer autoencoder had not stopped improving at the 2-hour budget; the other autoencoders here had many more epochs in the same time.
- The 50% lines flag different shares of val legit players per model (7.6%–11.7%), so that row compares models at slightly different false-alarm rates. Here `dil_1_32` uses dil_1_32 fitted's line (7.6%); `gru_report.md` pairs it with the Supervised CNN's (11.8%), so its 50% row differs between the two reports.
- The autoencoders' CS2CD detection in §2 uses all 795 CS2CD matches; §3 uses the 119-match test split.
- `tf_ctx` differs from `tf_base` in more than its input: it trained 3 h 48 min against 2 h, on a V100 with PyTorch 2.11.0 + CUDA 12.6 against the RTX 3080 with CUDA 12.8, and had 235 epochs by the 2-hour mark against 186. Its detection numbers come from the full run; there is no 2-hour model to score. Which of the 8 channels helps was not tested.
- CS2CD's cheaters were picked by people reviewing demos, who may have flagged mostly players who aim at or kill enemies they cannot see, which is what channels such as `vic_in_view` and `wall_kill` measure. The 17-channel gain may be smaller for subtler cheaters. Transformer fitted, context channels also trained on a different GPU (V100, CUDA 12.6) than the other supervised models.

## 6. Sources

| Numbers | Source |
|---|---|
| Transformer autoencoder | `runs/20261202-141830_tf_base/metrics.jsonl`, `cs2cd_check.jsonl` (`python -m eval.cs2cd_check --windows Scraper/kaggle/CS2CD/windows/kill_5s1s runs/20261202-141830_tf_base`); `python -m eval.summarise_run runs/20261202-141830_tf_base` |
| Transformer autoencoder with context channels | `runs/20261206-161033_tf_ctx/metrics.jsonl` (first 2 h = lowest `val_loss` with `elapsed_s` ≤ 7223), `cs2cd_check.jsonl` (`python -m eval.cs2cd_check --windows Scraper/kaggle/CS2CD/windows/kill_5s1s_ctx runs/20261206-161033_tf_ctx`); `python -m eval.summarise_run runs/20261202-141830_tf_base runs/20261206-161033_tf_ctx`; Slurm log `runs/slurm-260242.out` |
| GRU autoencoder | `runs/20261201-141521_gru_base/metrics.jsonl`, `cs2cd_check.jsonl` |
| CNN autoencoders | `runs/20261121-192648_latent32/metrics.jsonl`, `runs/20261122-095255_dil_1_32/cs2cd_check.jsonl`; 2-hour rankings in `training_runs_report.md` §6a |
| Supervised Transformer | `runs/20261201-184735_tf_mil/metrics.jsonl`, `test_eval.jsonl` (`python -m eval.mil_eval runs/20261201-184735_tf_mil --ae-run runs/20261202-141830_tf_base`), `test_cutoffs.jsonl` (`python -m eval.mil_cutoffs` with the same arguments) |
| Transformer fitted | `runs/20261202-162647_tf_mil_ae_init/metrics.jsonl`, `test_eval.jsonl`, `test_cutoffs.jsonl` (same commands, run `20261202-162647_tf_mil_ae_init`) |
| Transformer fitted, context channels | `runs/20261206-203901_tf_mil_ctx_ae_init/metrics.jsonl`, `test_eval.jsonl` (`python -m eval.mil_eval runs/20261206-203901_tf_mil_ctx_ae_init --ae-run runs/20261206-161033_tf_ctx`), `test_cutoffs.jsonl` (`python -m eval.mil_cutoffs` with the same arguments); Slurm log `runs/slurm-260298.out` |
| Simple baseline, 17 channels; Transformer autoencoder, context channels on test | the `logreg` and `ae_tf_ctx` rows of `runs/20261206-203901_tf_mil_ctx_ae_init/test_eval.jsonl`, the `ae` rows of its `test_cutoffs.jsonl` |
| Supervised GRU | `runs/20261201-162513_gru_mil/metrics.jsonl`, `test_eval.jsonl`, `test_cutoffs.jsonl` (`--ae-run runs/20261201-141521_gru_base`) |
| GRU fitted (side-by-side table) | `runs/20261201-165725_gru_mil_ae_init/test_cutoffs.jsonl` (`--ae-run runs/20261201-141521_gru_base`) |
| dil_1_32 fitted | `runs/20261125-163200_cnn_mil_ae_init/metrics.jsonl`, `test_eval.jsonl`, `test_cutoffs.jsonl` (`--ae-run runs/20261122-095255_dil_1_32`) |
| Simple baseline, autoencoder test rows | the `logreg` and `ae_*` rows of each supervised run's `test_eval.jsonl` |
