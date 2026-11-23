# Raw-input autoencoders, 4 min (2026-11-23)

- **Purpose:** user asked to train on the game's own values instead of per-channel standardised ones. Four best CS2CD detectors of test 1 (`dil_1_32`, `width32`, `base`, `latent32`), same settings and seed, 4-min wall clock, `data.raw: true`.
- **Code:** `train/train_ae.py` — `data.raw: true` writes `norm_stats.json` with mean 0 / std 1, so every eval script runs unchanged. Configs `configs/raw/*.yaml`.
- **Result:** val share of channel variation left (per-channel MSE ÷ CSDS train variance): crosshair error and speed ≈ 0; `d_yaw`, `d_pitch`, `ang_accel`, `ang_jerk`, `firing` ≈ 1.0 (unlearned). Mean 0.61–0.67 vs 0.009–0.034 for the same settings scaled at 4:00.
- **Detection (CS2CD, all 795 matches):** hand-checked PR-AUC 0.532–0.540 (chance 0.476); all 0.203–0.218 (chance 0.177). The four are nearly identical.
- **Why:** MSE in game units is dominated by large-unit channels (speed, crosshair error); small-unit aim channels contribute almost nothing to the loss.
- **Supervised CNN, raw, 4 min** (`runs/20261123-005226_cnn_mil`, `configs/raw/cnn_mil.yaml`, `data.raw` also in `train/train_mil.py`): best val PR-AUC 0.699 (epoch 18) vs 0.718 scaled. Test PR-AUC hand-checked / all 0.849 / 0.661 vs scaled 0.836 / 0.629; CIs overlap → tie. Label loss isn't dominated by large-unit channels. Raw AE on the same test bags: 0.519 / 0.192.
- Not compared on detection with 2-h scaled runs (time and scaling both differ). Report: `reports/stage3/training_runs_report.md` §5.
