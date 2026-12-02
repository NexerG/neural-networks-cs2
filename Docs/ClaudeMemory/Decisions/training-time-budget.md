# Training: time budget, runs, logging (2026-11-20)

## Experiment sequence (set by the user)
| Step | What | Budget per run | Configs |
|---|---|---|---|
| Pilot | baseline CNN AE, killer windows | 30 min | `configs/cnn_ae.yaml` |
| Test 1 | CNN variables, one factor at a time from baseline (8 runs) | 120 min | `configs/test1/*.yaml` |
| GRU | forward-only GRU autoencoder, killer windows; replaces test 3 ([gru-autoencoder.md](gru-autoencoder.md)) | 120 min | `configs/gru/gru_base.yaml` |
| Transformer | Transformer autoencoder, killer windows ([transformer.md](transformer.md)) | 120 min | `configs/transformer/tf_base.yaml` |
| ~~Test 3~~ | ~~best test-1 performers, 240 min~~ - dropped 2026-11-22 for the GRU | — | — |

Test 1 variants: base (width 64, latent 16, dilations [1,2,4,8], lr 1e-3); width 32/128; latent 8/32; dilations [1,2] / [1..32]; lr 3e-4.

## Stopping rule
- Wall clock, checked at each epoch end (after val): once elapsed ≥ budget the run stops, so the epoch the budget runs out in is finished (set by the user). Overshoot ≤ one epoch (~5 s with 384-tick windows). Clock starts after data load and includes per-epoch val.
- Superseded: checking after every batch and stopping mid-epoch (used by runs `20261120-153127_cnn_ae` and `20261120-165434_cnn_ae`).
- Equal GPU time per variant, not equal epochs: small models get more epochs.
- Rejected: fixed step count calibrated from the pilot. Reproducible from the seed, but each variant needs its own calibration and can drift out of the window.
- Nondeterminism: a rerun with the same seed can stop at a different step. `metrics.jsonl` records step and epoch_fraction.
- Constant-LR Adam: an LR schedule needs a known total step count.

## Model
- `CnnAutoencoder`: conv(9→w) → dilated k3 stack → 3× stride-2 conv (192→24) → 1×1 to latent; decoder mirrors with transposed convs → 1×1 to 9. MSE on standardised windows.
- Test-1 selection metric = val reconstruction MSE. Measures modelling of normal play, not cheater separation.

## Run layout and logging
- `runs/<YYYYmmdd-HHMMSS>_<config stem>/`: `config.yaml` (resolved + env), `norm_stats.json`, `train.log`, `metrics.jsonl`, `last.pt`, `best.pt` (lowest val).
- Every `log_every` steps: running loss, windows/s, epoch ETA, elapsed/budget, peak GPU memory. One JSON line per epoch.
- Plain `logging` to console and file; no tqdm.
- Train/val tensors live on the GPU, batches by `randperm`; no DataLoader.
- The GPU must be otherwise idle during a run, or that variant gets less compute.
