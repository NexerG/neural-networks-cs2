# 30-minute first run: CNN autoencoder on kill windows

**Run:** `runs/20261120-165434_cnn_ae` · **Config:** `configs/cnn_ae.yaml` · **Seed:** 0 · **Date:** 2026-11-20 · **Commit:** none (the project isn't a git repository yet)

## Purpose

This short run comes before test 1 (eight CNN variants × 2 h). It checks four things:
- the whole pipeline runs end to end on the cleaned data;
- how fast training is on the RTX 3080;
- whether training is stable and the model generalises to unseen matches;
- roughly when learning levels off.

It says **nothing about detecting cheaters**: the dataset has no labels (see [What this run does not show](#what-this-run-does-not-show)).

## Setup

| | |
|---|---|
| Data | Kill windows from the killer's view, 5 s before + 1 s after the kill: `(384 ticks, 9 channels)`. Processing is described in `data_processing.md` |
| Split | deduplicated and match-disjoint, seed 0. Train: 679 matches, 86,481 windows. Val: 146 matches, 18,315 windows. Test: not used |
| Input scaling | each channel scaled to mean 0, std 1 using train statistics only |
| Model | dilated 1D CNN autoencoder: width 64, latent 16 channels, dilations [1, 2, 4, 8]. 202,009 parameters |
| Bottleneck | 384 × 9 = 3,456 numbers in, 48 × 16 = 768 kept (4.5× compression) |
| Loss | mean squared reconstruction error (MSE) on the scaled windows |
| Optimiser | Adam, constant learning rate 1e-3, batch 256 |
| Stopping | 30-minute wall clock. This run used the earlier rule that stops in the middle of an epoch; later runs finish the current epoch |
| Environment | Python 3.13.3, PyTorch 2.11.0 + CUDA 12.8, NVIDIA RTX 3080 (10 GB) |

## Results

| Run | Epochs | Steps | Training time | Best val MSE (epoch) | Final train MSE | Final val MSE |
|---|---|---|---|---|---|---|
| `20261120-165434_cnn_ae` | 399 (the last 44% complete) | 134,673 | 30:00 | 0.0028 (251, at 18:52) | 0.0032 | 0.0038 |

- **Speed:** median 21,200 training windows/s (range 18,503–21,475). Each epoch took 4.5 s on average, including validation.
- **Memory:** peak GPU memory 1.71 GB. Loading the data took 4 s.

### Learning curve

| Epoch | Time | Train MSE | Val MSE |
|---|---|---|---|
| 1 | 0:05 | 0.6984 | 0.5105 |
| 10 | 0:46 | 0.0884 | 0.0882 |
| 25 | 1:53 | 0.0360 | 0.0416 |
| 50 | 3:44 | 0.0537 | 0.0380 |
| 100 | 7:31 | 0.0075 | 0.0052 |
| 150 | 11:14 | 0.0049 | 0.0036 |
| 200 | 15:02 | 0.0053 | 0.0049 |
| **251** | **18:52** | **0.0033** | **0.0028** (best) |
| 300 | 22:41 | 0.0411 | 0.0359 (spike) |
| 350 | 26:26 | 0.0039 | 0.0045 |
| 399 | 30:00 | 0.0032 | 0.0038 |

| Epochs | Train median | Val median | Val min | Val max |
|---|---|---|---|---|
| 1–25 | 0.0739 | 0.0713 | 0.0374 | 0.5105 |
| 26–100 | 0.0101 | 0.0102 | 0.0044 | 0.0380 |
| 101–200 | 0.0050 | 0.0048 | 0.0033 | 0.0127 |
| 201–300 | 0.0041 | 0.0039 | 0.0028 | 0.0705 |
| 301–399 | 0.0046 | 0.0046 | 0.0029 | 0.2190 |

### Where the remaining error is (best checkpoint, val split)

| Channel | MSE |
|---|---|
| `d_pitch` | 0.0089 |
| `d_xhair_err` | 0.0062 |
| `speed_2d` | 0.0027 |
| `ang_jerk` | 0.0022 |
| `d_yaw` | 0.0020 |
| `ang_accel` | 0.0018 |
| `ang_speed` | 0.0007 |
| `firing` | 0.0005 |
| `xhair_err` | 0.0002 |

- **Error is spread across many windows.** The 10 worst val windows account for 5.3% of the total error, and the worst 100 for 14.6%.
- **The worst windows** are rifle and SMG kills (AK-47, P90, MP9) on Inferno and Mirage. They're dominated by sudden changes in crosshair-to-target angle (`d_xhair_err`) or by aim jerk, i.e. fast flicks.

## Findings

1. **The model learns and generalises to unseen matches.** Train and val MSE stay together through the whole run. Over the last 100 epochs the median gap is 0.00004, so there's no sign of memorising the training matches.
2. **Learning levels off at about 19 minutes.** The best epoch was 251, and val never improved again in the remaining 148 epochs (11 minutes). The median val over epochs 301–399 is slightly higher than over 201–300.
3. **Training has occasional spikes.** At some epochs the loss suddenly jumps on train and val together, then recovers within a few epochs (e.g. epoch 300: train 0.0411, val 0.0359; epoch 338: val 0.219). Because train jumps too, these are optimisation upsets, not overfitting. They likely come from the constant learning rate combined with a few very large standardised values in the aim channels (up to about 230 standard deviations in `ang_jerk`). The saved best checkpoint is unaffected.
4. **No glitch windows dominate the error any more.** In the earlier, invalid run, 10 windows made up 76% of val error at its last checkpoint. The cause was round-reset jumps, which are now cut out.

## What this means for test 1

- **Each 2 h variant will probably spend most of its time on a plateau** with a learning rate of 1e-3. The `lr3e-4` variant will show whether a lower rate keeps improving for longer.
- **Selection:** compare the best val MSE, i.e. the lowest point of each run, not the final epoch, because the spikes make the last value noisy.
- **Lower val MSE is not automatically a better detector.** A model that rebuilds every window well also rebuilds unusual aim, which leaves less to flag. Choosing variants for test 3 should also look at the windows with the highest error.

## What this run does not show

- **Detection of cheaters:** CSDS has no labels. A labelled check on CS2CD is planned for later.
- **Generalisation to new players:** the same person can appear in train and val matches (no player identity in CSDS), so val may be optimistic for unseen players.
- **Test-set performance:** the test split was not used.
- **Variation between seeds:** one run, one seed. Re-running with the same seed can stop at a slightly different step, because stopping is by time.

## Earlier run (not comparable)

`runs/20261120-153127_cnn_ae` (3 s windows) used a split that contained duplicate matches across train, val and test. Its validation numbers are invalid. It only showed that the time budget and logging work: 604 epochs in 30:00 at about 37,000 windows/s.

## Sources

| Numbers | Source |
|---|---|
| Setup, environment | `runs/20261120-165434_cnn_ae/config.yaml`, `train.log` |
| Epochs, losses, times, curves | `runs/20261120-165434_cnn_ae/metrics.jsonl` |
| Speed, GPU memory | `train.log` progress lines |
| Per-channel error, worst windows | `best.pt` evaluated on the val split with the run's `norm_stats.json` |
| Earlier run | `runs/20261120-153127_cnn_ae/train.log` |
