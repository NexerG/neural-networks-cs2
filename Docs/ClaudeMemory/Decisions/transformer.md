# Transformer autoencoder, Supervised Transformer, Transformer fitted (2026-12-01)

- **Purpose (user, 2026-12-01):** the Transformer counterparts of the CNN and GRU trios; closes Stage 1 RQ-1 (CNN vs GRU vs Transformer, supervised and unsupervised).
- **Names (proposed, accepted with the plan):** Transformer autoencoder, Supervised Transformer, Transformer fitted.
- **Order (user):** code all three, smoke-test, train the Supervised Transformer, then stop. The autoencoder and the fitted model wait for the user's go.

## Model (`models/tf_ae.py`, `models/tf_mil.py`)
- `TickEncoder`: linear 9 → 64 per tick, plus sine/cosine position codes, then 2 Transformer layers (4 heads, feed-forward 256, ReLU, dropout 0, pre-norm) and a final LayerNorm. Self-attention over all 384 ticks.
- Both directions (recommended, accepted): every tick attends to the whole window, as a standard Transformer encoder and AntiCheatPT. Rejected: causal mask to match the forward-only GRU. The CNN also looks both ways.
- Sine/cosine position codes: no weights, no window-length setting. Rejected: learned position vectors.
- Pre-norm: trains at the shared constant lr 1e-3 without a warm-up schedule. Rejected: warm-up (no other model has one).
- Dropout 0: the CNN and GRU have none.
- Autoencoder: same bottleneck as CNN base and the GRU (8-tick block mean → latent 16; 48 × 16 = 768 numbers per window). Decoder: latent → 64, repeated for each tick of its block, position codes added again (without them the decoder sees the 8 ticks of a block as identical), 2 more layers, linear → 9. No teacher forcing.
- MIL: window vector = mean of the 384 tick outputs; attention pooling and head identical to `CnnMil` / `GruMil`; encodes real windows only, as `GruMil`.
- Size: d_model 64, ff 256, 2 + 2 layers = the closest autoencoder size to the other two. Autoencoder 203,545 (CNN base 202,009, GRU 202,489); MIL 105,026 (Supervised CNN 129,538, Supervised GRU 93,058).

## Code
- `train_ae.build_model` / `train_mil.build_mil` pick the Transformer from `model.type: transformer`.
- `load_ae_encoder` copies the autoencoder's `enc.*` (28 tensors) into `TransformerMil.encoder`; the size check compares d_model, heads, ff, layers.
- Score key `tf_mil` in `mil_eval` / `mil_cutoffs`; `mil_cutoffs` result key prefix = `key.split("_")[0]` (cnn / gru unchanged).
- `configs/mil/tf_mil_ae_init.yaml`: `init_ae_run: runs/20261202-141830_tf_base`.

## Smoke checks (scratch configs, 1 min)
- Autoencoder: 2 epochs, val MSE 0.4976 → 0.4384, ~2,700 windows/s, peak 2.85 GB.
- Supervised: 5 epochs, val PR-AUC 0.6943 → 0.7243, peak 2.61 GB. Fitted from the smoke autoencoder: 28 copied / 0 skipped, max abs diff 0.0.
- Attention sums to 1 (±1e-7) over real windows, 0 on padding; a bag scored alone vs in its batch: max diff 1.79e-07.
- 32 largest train bags in one batch (1,392 windows), forward + backward: 5.33 GB.
- All 4 CNN / GRU MIL and 2 autoencoder `best.pt` load strictly; CNN encoder copy (20, 2) and GRU (8, 0) unchanged.
- Same seed is not bit-identical: the real run matched the smoke run's val PR-AUC for epochs 1-3, then differed in the 4th decimal at epoch 4 (0.7100 vs 0.7099).

## Runs
- Supervised Transformer: `runs/20261201-184735_tf_mil` (`configs/mil/tf_mil.yaml`); best val PR-AUC 0.7519 (ROC-AUC 0.9196) at epoch 11 (2.4 min); stopped on no improvement at 32.5 min, epoch 152; peak GPU 2.81 GB. Train loss reached 0.0000 while val loss rose to 3.78: it memorises the training bags after its best epoch, like the CNN and GRU runs.
- Transformer autoencoder: `runs/20261202-141830_tf_base` (`configs/transformer/tf_base.yaml`); stopped on the 2 h budget at epoch 186; best val MSE 0.01671 at epoch 170 (1:50), final 0.02442; peak GPU 2.85 GB. Still improving at the budget: last 30 min had its lowest val (median 0.0192). Same budget: GRU autoencoder 0.00453, CNN base 0.00231, dil_1_32 0.00197. Worst channels `d_pitch` 0.043, `d_xhair_err` 0.029. CS2CD check (all 795 matches): PR-AUC 0.5531 hand-checked / 0.2250 all, last of the ten 2-hour autoencoders (`latent8` 0.5671).
- Report `reports/stage3/transformer_report.md` compares each Transformer with the best CNN and GRU of its kind, picked per table: `latent32` (val MSE), `dil_1_32` (CS2CD PR-AUC), dil_1_32 fitted and Supervised GRU (val PR-AUC, also best on test). `dil_1_32`'s 50% line is paired with dil_1_32 fitted there (7.6%), with the Supervised CNN in `gru_report.md` (11.8%).
- Transformer fitted: `runs/20261202-162647_tf_mil_ae_init` (`configs/mil/tf_mil_ae_init.yaml`); encoder 28 tensors copied, 0 skipped; best val PR-AUC 0.7566 (ROC-AUC 0.9109) at epoch 16 (3.8 min); stopped on no improvement at 33.8 min, epoch 147; peak GPU 2.81 GB. Train loss 0.0001, val loss 3.46 at the stop.

## Test results (`eval.mil_eval`, `--ae-run runs/20261202-141830_tf_base`; 95% CI = 1,000 bag bootstraps)
| Model | Group | PR-AUC | PR-AUC 95% CI | ROC-AUC | precision@50 | precision@100 | recall@fpr0.01 |
|---|---|---|---|---|---|---|---|
| Supervised Transformer | reviewed | 0.8942 | 0.838-0.934 | 0.8829 | 1.00 | 0.97 | 0.5106 |
| Transformer fitted | reviewed | 0.9019 | 0.849-0.940 | 0.8941 | 1.00 | 0.96 | 0.4309 |
| Transformer autoencoder | reviewed | 0.5682 | 0.487-0.659 | 0.5730 | 0.64 | 0.55 | 0.0851 |
| logreg | reviewed | 0.8293 | 0.757-0.893 | 0.8568 | 0.92 | 0.87 | 0.1755 |
| Supervised Transformer | all | 0.7085 | 0.592-0.821 | 0.9053 | 0.86 | 0.82 | 0.2500 |
| Transformer fitted | all | 0.7118 | 0.584-0.824 | 0.9093 | 0.86 | 0.81 | 0.3085 |
| Transformer autoencoder | all | 0.2233 | 0.157-0.310 | 0.5404 | 0.36 | 0.29 | 0.0426 |
| logreg | all | 0.6356 | 0.513-0.749 | 0.8969 | 0.72 | 0.72 | 0.1223 |

- Test bags: reviewed 404 (188 cheater), all 1,089 (188 cheater); chance PR-AUC 0.4653 / 0.1726.
- Both supervised PR-AUC CIs overlap each other and logreg's.
- Premier CS Rating terciles (`test_eval.jsonl`): Supervised Transformer PR-AUC 0.6155 / 0.6377 / 0.9177 (8 / 14 / 46 cheaters), Transformer fitted 0.3730 / 0.6465 / 0.9432, Transformer autoencoder 0.0473 / 0.1601 / 0.4000, logreg 0.5119 / 0.5863 / 0.8593.
- `mil_cutoffs`, line at 1% val false alarms: Supervised Transformer catches 43/188 test cheaters (0/216 reviewed legit, 8/901 all legit), Transformer fitted 34/188 (0/216, 7/901), Transformer autoencoder 2/188 (0/216, 4/901). At 5%: 108/188, 123/188, 19/188.
