# GRU autoencoder (2026-11-22)

## Place in the sequence (set by the user)
- Replaces test 3 (4 h on the best test-1 variants): longer CNN runs would only refine a model that isn't the end point.
- Runs after test 1, before victim view (test 2), so victim view can be tried on whichever model wins.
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
