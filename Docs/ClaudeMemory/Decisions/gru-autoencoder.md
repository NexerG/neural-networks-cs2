# GRU autoencoder (2026-11-22)

## Place in the sequence (set by the user)
- Replaces test 3 (4 h on the best test-1 variants): longer CNN runs would only refine a model that isn't the end point.
- Runs after test 1.
- Next rung of the proposal's model ladder (CNN → GRU/LSTM → Transformer). GRU over LSTM: fewer gates, one design to defend.

## Direction: forward-only (set by the user)
- Encoder and decoder GRUs both read start → end. CS2 play unfolds forward; the model only uses what came before.
- Rejected: bidirectional. It would match the CNN, whose filters look both ways (base's dilated part: 16 ticks each side), but reads the window in both directions.
- Consequence: GRU vs CNN changes layer type and direction together. A causal CNN (filters reading only past ticks) would separate them; not run.
- Reach: the rebuild of tick t depends on input up to the end of its 8-tick block (≤ 7 ticks ahead), because each bottleneck step summarises a whole block.

## Bottleneck
- Same as CNN base: 48 steps × latent 16 = 768 numbers per window. GRU outputs averaged over each 8-tick block, then linear to the latent.
- Test 1's largest effect was the latent size, so matching it means the comparison tests the layer type, not the bottleneck.
- Rejected: one 768-number vector for the whole window (classic sequence autoencoder) - changes the bottleneck shape as well.
- The decoder's only input is the upsampled latent, never the real ticks (no teacher forcing); fed the real ticks, it could copy them past the bottleneck.

## Settings
- `configs/gru/gru_base.yaml`: hidden 96, 2 layers, latent 16 → 202,489 parameters (CNN base 202,009). Set by the user to match base's size; hidden 64 gave 91,993, and test 1 showed size matters (width32).
- Named `gru_base` so the run folder doesn't end in `_base` like CNN base's.
- Training identical to test-1 base: seed 0, Adam lr 1e-3 constant, batch 256, 2 h wall clock, same split and windows.
- `model.type` selects the model in `train.train_ae.build_model`; a config without it builds the CNN, so test-1 configs are unchanged.

## Results (`runs/20261201-141521_gru_base`, 2026-12-01)
| Run | Best val MSE (epoch) | CS2CD reviewed PR-AUC | CS2CD all PR-AUC | CS2CD reviewed recall@fpr0.01 | CS2CD all recall@fpr0.01 |
|---|---|---|---|---|---|
| `20261122-095255_dil_1_32` | 0.00197 (1110) | 0.6816 | 0.3296 | 0.1087 | 0.0688 |
| `20261201-141521_gru_base` | 0.00453 (671) | 0.6188 | 0.2689 | 0.0876 | 0.0633 |

- CS2CD = `eval.cs2cd_check` player-match ranking (reviewed 2,686 / 1,279 cheaters; all 7,247 / 1,279). Test-bag rows vs the supervised models: [gru-mil.md](gru-mil.md).
- Val MSE unstable: spikes up to 0.44 in the first 30 min and up to 0.67 after epoch 671; `best.pt` = epoch 671.
- Hardest channel at `best.pt`: `d_pitch` (val MSE 0.01407), then `d_xhair_err` (0.00854).
