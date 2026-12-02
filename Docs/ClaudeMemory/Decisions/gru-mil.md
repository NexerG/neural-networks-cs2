# Supervised GRU and GRU fitted (2026-12-01)

- **Purpose (user, 2026-12-01):** the GRU counterparts of the CNN models: the GRU autoencoder (`configs/gru/gru_base.yaml`, [gru-autoencoder.md](gru-autoencoder.md)), a supervised GRU on CS2CD labels, and the GRU autoencoder then fitted with the CS2CD labels. Stage 1 RQ-1: CNN vs GRU, supervised and unsupervised.
- **Names (proposed, not yet confirmed by the user):** GRU autoencoder, Supervised GRU, GRU fitted.

## Model (`models/gru_mil.py`, `GruMil`)
- Window encoder = forward-only GRU (9 → hidden 96, 2 layers); window vector = mean of its 384 outputs, as `CnnMil` averages over time. Attention pooling and head identical to `CnnMil`.
- Rejected: last hidden state as the window vector. Forward-only, so it leans toward the last ticks (1 s after the kill).
- Size fixed by the GRU autoencoder (hidden 96, 2 layers) so the fitted copy is exact: 93,058 parameters vs Supervised CNN 129,538. Not matched.
- Encoder runs on real windows only (`h[mask]`); padding slots get a zero vector and zero attention. `gather` pads every bag to the batch's longest (train bags: median 11, max 60 windows), so encoding the padded batch put up to 1,920 windows through the GRU for 415 real ones: peak 10.34 GB, over the card's 10 GB. `CnnMil` still encodes padding (2.76 GB).
  - Same weights, old vs new: val logits and attention identical; gradients on the 10 most-padded train batches max abs diff 2.5e-6.
  - Peak memory: batch with the 60-window bag 10.34 → 3.02 GB; 32 largest bags 7.79 GB; 1-min smoke run 3.71 GB.
  - The first Supervised GRU run (old forward, stopped at 21 min) was deleted.

## Code
- `train_mil.build_mil` picks `GruMil` / `CnnMil` from `model.type`.
- `load_ae_encoder` reads the AE's `model.type`: GRU AE `enc.*` (8 tensors) → `GruMil.encoder`; `to_latent` and decoder dropped. Asserts type and (hidden, layers) equal.
- `eval/mil_eval.py` score key `gru_mil` for GRU runs; `cnn_mil` unchanged.
- Training settings as the CNN pair: seed 0, Adam lr 1e-3, 32 bags, `pos_weight` from train bags, `best.pt` = best val PR-AUC. Norm stats: Supervised GRU = CS2CD train; GRU fitted = the GRU autoencoder's (CSDS train).

## Smoke checks (scratch configs, 1 min)
- Weight copy: 8 copied / 0 skipped, max abs diff 0.0 vs AE `best.pt`.
- Attention sums to 1 (±1e-7) over real windows; a bag scored alone matches its in-batch score (−3.0778 both).
- Both CNN runs' `best.pt` load strictly through `build_mil`.

## Runs
- GRU autoencoder: `runs/20261201-141521_gru_base` (results in [gru-autoencoder.md](gru-autoencoder.md)).
- Supervised GRU: `runs/20261201-162513_gru_mil`; best val PR-AUC 0.7559 at epoch 43; stopped on no improvement at 32 min.
- GRU fitted: `runs/20261201-165725_gru_mil_ae_init`; best val PR-AUC 0.7056 at epoch 390; stopped on no improvement at 48 min.
- Peak GPU memory 4.06 GB in both. Supervised CNN had no patience stop (2 h; best at epoch 9).

## Test results (`eval.mil_eval`, `--ae-run` = the model's own autoencoder; 95% CI = 1,000 bag bootstraps)
| Model | Group | PR-AUC | PR-AUC 95% CI | ROC-AUC | precision@50 | precision@100 | recall@fpr0.01 |
|---|---|---|---|---|---|---|---|
| Supervised CNN | reviewed | 0.8363 | 0.763-0.894 | 0.8565 | 0.94 | 0.88 | 0.1596 |
| dil_1_32 fitted | reviewed | 0.8944 | 0.839-0.934 | 0.8888 | 1.00 | 0.96 | 0.3830 |
| Supervised GRU | reviewed | 0.8984 | 0.831-0.948 | 0.9083 | 0.94 | 0.95 | 0.1862 |
| GRU fitted | reviewed | 0.8531 | 0.782-0.907 | 0.8460 | 0.98 | 0.93 | 0.3191 |
| logreg | reviewed | 0.8293 | 0.757-0.893 | 0.8568 | 0.92 | 0.87 | 0.1755 |
| dil_1_32 | reviewed | 0.6768 | 0.594-0.758 | 0.6658 | 0.82 | 0.70 | 0.1436 |
| GRU autoencoder | reviewed | 0.6365 | 0.557-0.716 | 0.6304 | 0.80 | 0.63 | 0.1117 |
| Supervised CNN | all | 0.6293 | 0.505-0.750 | 0.8917 | 0.72 | 0.71 | 0.0957 |
| dil_1_32 fitted | all | 0.6849 | 0.564-0.805 | 0.9045 | 0.78 | 0.78 | 0.1915 |
| Supervised GRU | all | 0.7109 | 0.596-0.825 | 0.9214 | 0.76 | 0.80 | 0.1702 |
| GRU fitted | all | 0.6378 | 0.523-0.758 | 0.8831 | 0.74 | 0.76 | 0.1702 |
| logreg | all | 0.6356 | 0.513-0.749 | 0.8969 | 0.72 | 0.72 | 0.1223 |
| dil_1_32 | all | 0.2991 | 0.209-0.412 | 0.6222 | 0.50 | 0.40 | 0.0479 |
| GRU autoencoder | all | 0.2705 | 0.192-0.368 | 0.5896 | 0.46 | 0.40 | 0.0638 |

- Test bags: reviewed 404 (188 cheater), all 1,089 (188 cheater); chance PR-AUC 0.4653 / 0.1726.
- Every supervised PR-AUC CI overlaps the others' and logreg's. Fitting from the autoencoder raised the CNN's PR-AUC point estimates and lowered the GRU's; both fitted models have the highest recall@fpr0.01 (reviewed).
- Premier CS Rating terciles (`test_eval.jsonl`): Supervised GRU PR-AUC 0.5817 / 0.5457 / 0.9533 (8 / 14 / 46 cheaters), GRU fitted 0.3402 / 0.5584 / 0.9297, logreg 0.5119 / 0.5863 / 0.8593.
