# dil_1_32 fitted: supervised CNN started from dil_1_32's encoder (2026-11-25)

- **Names (user's, use these):** Supervised CNN = `runs/20261122-210637_cnn_mil`; dil_1_32 = the autoencoder `runs/20261122-095255_dil_1_32`; dil_1_32 fitted = `runs/20261125-163200_cnn_mil_ae_init`. `eval/mil_eval.py` labels any CNN it scores `cnn_mil`, so in this run's `test_eval.jsonl` the key `cnn_mil` means dil_1_32 fitted.

- **Purpose:** the step set aside in `cnn-mil-cs2cd.md`. Does learning normal aim from unlabelled CSDS (86k train windows) help the labelled CS2CD model, which memorised its 5,074 train bags after ~20 epochs?
- **Source model:** 2 h `dil_1_32` autoencoder (`runs/20261122-095255_dil_1_32`), the best CS2CD detector of test 1. `latent32` rebuilds better but detects worse; the GRU has not been run.
- **One factor changed** vs the Supervised CNN: the starting weights, and with them the input scaling. Same split, seed 0, lr 1e-3, 32 bags, `pos_weight` 4.695, attention size 64. Encoder trained, not frozen.

## Code (`train/train_mil.py`, `configs/mil/cnn_mil_ae_init.yaml`)
- `paths.init_ae_run` → `load_ae_encoder` copies AE `encoder.0`–`encoder.19` (20 tensors) into `CnnMil.encoder` with a strict load. The AE's 1×1 latent conv (`encoder.20`, 2 tensors) has no counterpart and is dropped. Asserts the AE's width and dilations equal the config's.
- Norm stats = the AE run's `norm_stats.json` (CSDS train), not CS2CD train: the scale the encoder learned on. Both are train-only. The run's `norm_stats.json` holds them, so `eval/mil_eval.py` runs unchanged.
- `train.patience_min` = wall-clock early stop: stop when val PR-AUC hasn't improved for that many minutes, checked at epoch end. Budget 2 h + 30 min patience (user's choice).
- Scaled inputs (user's choice). The raw-input AEs never learned the aim channels, so there is no usable raw encoder.
- Offered, not run: frozen encoder (only attention + head learn).

## Checks
- Smoke (scratch config, 2 min, patience 0.2 min): 20 copied / 2 skipped. Copied tensors max abs diff 0.0 vs AE `best.pt`. `norm_stats.json` identical to the AE's. Stopped on `no_improvement` at the first epoch end ≥ 12 s after the best.

## Run `runs/20261125-163200_cnn_mil_ae_init`
- Stopped on no improvement at 32:01, 368 epochs. Best val PR-AUC 0.7246 at epoch 22 (1:59); Supervised CNN 0.7179 at epoch 9 (1:21).
- Head start: epoch-1 val PR-AUC 0.690 vs 0.621, train loss 0.845 vs 1.037.
- Still overfits: val loss leaves its 0.66–0.80 band from ~epoch 19 (> 1.0 by epoch 21), train loss → 0, val PR-AUC settles ~0.60. Best is a peak in a noisy curve (0.65–0.72 over epochs 1–22).

## Test (same 1,089 bags, 1,000 bootstrap resamples of matches, seed 0)

| Model | Group | PR-AUC | PR-AUC 95% CI | ROC-AUC | P@50 | P@100 | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|
| chance | reviewed | 0.4653 | | 0.5000 | 0.4653 | 0.4653 | 0.0100 |
| dil_1_32 fitted | reviewed | 0.8944 | 0.839–0.934 | 0.8888 | 1.00 | 0.96 | 0.3830 |
| Supervised CNN | reviewed | 0.8363 | 0.763–0.894 | 0.8565 | 0.94 | 0.88 | 0.1596 |
| logreg | reviewed | 0.8293 | 0.757–0.893 | 0.8568 | 0.92 | 0.87 | 0.1755 |
| dil_1_32 | reviewed | 0.6768 | 0.594–0.758 | 0.6658 | 0.82 | 0.70 | 0.1436 |
| chance | all | 0.1726 | | 0.5000 | 0.1726 | 0.1726 | 0.0100 |
| dil_1_32 fitted | all | 0.6849 | 0.564–0.805 | 0.9045 | 0.78 | 0.78 | 0.1915 |
| Supervised CNN | all | 0.6293 | 0.505–0.750 | 0.8917 | 0.72 | 0.71 | 0.0957 |
| logreg | all | 0.6356 | 0.513–0.749 | 0.8969 | 0.72 | 0.72 | 0.1223 |
| dil_1_32 | all | 0.2991 | 0.209–0.412 | 0.6222 | 0.50 | 0.40 | 0.0479 |

- Highest on every metric, but the PR-AUC CIs overlap logreg's and the Supervised CNN's; one seed → not yet a win over the aggregate baseline.
- Recall at 1% FPR on reviewed rests on 216 legit bags (1% ≈ 2 bags): noisy.
- Leakage checked: CSDS shares 0 of 795 CS2CD matches; norm stats from CSDS train; CS2CD split unchanged; test scored once.
- Not run: more seeds, frozen encoder.

## Yes / no counts (`eval/mil_cutoffs.py` → `test_cutoffs.jsonl`; lines fixed on val, test all: 188 cheaters, 901 legit)

| Rule | Model | Caught | Missed | Legit accused |
|---|---|---|---|---|
| 1% val false alarms | Supervised CNN | 36 | 152 | 14 |
| 1% val false alarms | dil_1_32 | 5 | 183 | 5 |
| 1% val false alarms | dil_1_32 fitted | 31 | 157 | 9 |
| 5% val false alarms | Supervised CNN | 106 | 82 | 50 |
| 5% val false alarms | dil_1_32 | 29 | 159 | 37 |
| 5% val false alarms | dil_1_32 fitted | 123 | 65 | 43 |
| own 50% line (7.7% val FA) | dil_1_32 fitted | 139 | 49 | 78 |
| 7.6% val FA | dil_1_32 | 40 | 148 | 50 |

- vs Supervised CNN: mixed. At 1% fewer caught and fewer accused; at 5% better on both. Recall at 1% FPR in the ranking table (0.19 vs 0.10) sets its line on test, so it overstates the gain.
- dil_1_32 fitted's own 50% line flags 7.7% of val legit, the Supervised CNN's 11.9% (`pos_weight` shifts both), so the "CNN 50% line" rule is not the same false-alarm share across the two CNNs. Report uses each CNN's own line (user's choice, 2026-11-25) over matching the 11.9% share.
