---
Created: 2026-11-23T00:31:31+02:00
Modified: 2026-11-23T00:41:08+02:00
---
# CS2CD supervised CNN: attention-pooled 1D CNN on labelled CS2 matches

**Status:** done, test split used once · **Run:** `runs/20261122-210637_cnn_mil` (`configs/mil/cnn_mil.yaml`, seed 0) · **Train:** `python -m train.train_mil --config configs/mil/cnn_mil.yaml` · **Eval:** `python -m eval.mil_eval runs/20261122-210637_cnn_mil --ae-run runs/20261122-095255_dil_1_32` · **Results:** `runs/20261122-210637_cnn_mil/test_eval.jsonl`, `test_attention.parquet` · **Date:** 2026-11-22 · **Commit:** none (the project isn't a git repository yet)

## Purpose

The proposal's primary model, trained with labels. The autoencoders only learned what normal aim looks like; this model is told which players are cheaters. One bag = one killer in one match, holding all their `kill_5s1s` windows. The model scores every window, attention decides which windows count, and the weighted mix gives one score per player-match. It is compared on the same test bags with the best autoencoder (`dil_1_32`) and a logistic regression on simple per-player averages.

## Data and split

|  |  |
| --- | --- |
| Windows | CS2CD `kill_5s1s`, `(384, 9)`, extraction as in `cs2cd_check_report.md` |
| Split | `data/cs2cd_split_manifest.json`, 70/15/15 over matches, seed 0, stratified by reviewed / unreviewed folder, match-disjoint |
| Train | 555 matches, 5,074 bags, 891 cheaters (17.6%) |
| Val | 119 matches, 1,084 bags, 200 cheaters (18.5%) |
| Test | 119 matches, 1,089 bags, 188 cheaters (17.3%) |
| Labels | cheater = listed in the match's `cheaters`. Unreviewed matches count as all legit |
| Normalisation | per-channel mean / std from train windows |

## Model and training

|  |  |
| --- | --- |
| Window encoder | `dil_1_32` autoencoder's encoder shape: width 64, dilations [1, 2, 4, 8, 16, 32], 3 stride-2 convs, mean over time |
| Pooling | attention: linear(64→64) → tanh → linear(→1), softmax over the bag's windows |
| Loss | BCE with `pos_weight` 4.69 (legit / cheater train bags) |
| Optimiser | Adam, lr 1e-3, 32 bags per batch |
| Budget | 2 h wall clock, 1,277 epochs; `best.pt` = best val PR-AUC |
| Best epoch | **9** (81 s in), val PR-AUC 0.7179, val ROC-AUC 0.9057 |

### Training curve (val split)

| Epoch | Train loss | Val loss | Val PR-AUC | Val ROC-AUC |
| --- | --- | --- | --- | --- |
| 1 | 1.0374 | 0.8241 | 0.6207 | 0.8585 |
| 5 | 0.6729 | 0.6593 | 0.7090 | 0.9051 |
| 9 (best) | 0.6504 | 0.7310 | 0.7179 | 0.9057 |
| 20 | 0.5452 | 0.6601 | 0.7048 | 0.9060 |
| 30 | 0.4191 | 0.7671 | 0.6301 | 0.8917 |
| 100 | 0.0909 | 2.4278 | 0.5460 | 0.8607 |
| 1277 (last) | 0.0000 | 10.0534 | 0.5918 | 0.8638 |

The model peaks within the first ~20 epochs and then memorises the 5,074 training bags (train loss reaches 0). Everything after epoch ~20 is overfitting; `best.pt` comes from before it.

### Layers

Both models share the same window encoder (layers 0–19). Shapes are for one window, channels × ticks. Every conv layer is followed by a ReLU (no parameters).

**Autoencoder `dil_1_32`, 251,417 parameters**

| Part | Layer(s) | What it does | Output | Parameters |
| --- | --- | --- | --- | --- |
| Input |  | one kill window | 9 × 384 |  |
| Encoder | `encoder.0` conv, kernel 3 | first look at 3 neighbouring ticks, 9 → 64 channels | 64 × 384 | 1,792 |
|  | `encoder.2`–`12` 6 dilated convs, dilation 1, 2, 4, 8, 16, 32 | each sees 3 ticks spaced further apart (about 2 s of aim by the last) | 64 × 384 | 6 × 12,352 |
|  | `encoder.14`–`18` 3 stride-2 convs | each halves the time length | 64 × 192 → 96 → 48 | 3 × 16,448 |
|  | `encoder.20` 1×1 conv | squeezes to the code | 16 × 48 (768 numbers, vs 3,456 in) | 1,040 |
| Decoder | `decoder.0` 1×1 conv | 16 → 64 channels | 64 × 48 | 1,088 |
|  | `decoder.2`–`6` 3 transposed convs | each doubles the time length | 64 × 96 → 192 → 384 | 3 × 16,448 |
|  | `decoder.8`–`18` 6 dilated convs, 1 … 32 | rebuild the detail | 64 × 384 | 6 × 12,352 |
|  | `decoder.20` 1×1 conv | back to 9 channels | 9 × 384 (rebuilt window) | 585 |

**Supervised CNN `cnn_mil`, 129,538 parameters**

| Part | Layer(s) | What it does | Output | Parameters |
| --- | --- | --- | --- | --- |
| Input |  | all of one player's kill windows in one match | windows × 9 × 384 |  |
| Encoder, per window | `encoder.0`–`18` | same as the autoencoder's encoder, without the 16-channel squeeze | 64 × 48 per window | 125,248 |
|  | mean over time | averages the 48 time steps | 64 per window | 0 |
| Attention | `attention.0` linear 64→64 + tanh, `attention.2` linear 64→1 | how much each kill matters | 1 per window | 4,160 + 65 |
|  | softmax over the bag, weighted sum | weights add to 1; blends the windows | 64 per player-match | 0 |
| Head | `head` linear 64→1 | one suspicion score | 1 logit | 65 |

### Time to best checkpoint, every CNN run so far

From each run's `metrics.jsonl`; the best epoch matches the epoch stored in `best.pt` for every run. An autoencoder epoch is one pass over the CSDS train windows; a supervised epoch is one pass over the 5,074 CS2CD train bags, so compare minutes, not epochs.

| Run | Model | Best picked by | Best epoch | Minutes to best | Total epochs | Total minutes |
| --- | --- | --- | --- | --- | --- | --- |
| `20261120-153127_cnn_ae` | Autoencoder, 30-min pilot | lowest val loss | 220 | 11.1 | 604 | 30.0 |
| `20261120-165434_cnn_ae` | Autoencoder, 30-min pilot | lowest val loss | 251 | 18.9 | 399 | 30.0 |
| `20261120-174513_base` | Autoencoder, test 1 | lowest val loss | 581 | 42.9 | 1,629 | 120.1 |
| `20261120-194845_width32` | Autoencoder, test 1 | lowest val loss | 2,547 | 100.6 | 3,041 | 120.0 |
| `20261121-134031_width128` | Autoencoder, test 1 | lowest val loss | 546 | 108.3 | 606 | 120.1 |
| `20261121-154536_latent8` | Autoencoder, test 1 | lowest val loss | 1,217 | 92.4 | 1,580 | 120.0 |
| `20261121-192648_latent32` | Autoencoder, test 1 | lowest val loss | 1,535 | 117.1 | 1,572 | 120.1 |
| `20261121-215530_dil_1_2` | Autoencoder, test 1 | lowest val loss | 2,154 | 107.3 | 2,408 | 120.0 |
| `20261122-095255_dil_1_32` | Autoencoder, test 1 | lowest val loss | 1,110 | 107.8 | 1,237 | 120.1 |
| `20261122-121755_lr3e-4` | Autoencoder, test 1 | lowest val loss | 1,586 | 118.3 | 1,610 | 120.1 |
| `20261122-210637_cnn_mil` | Supervised CNN | highest val PR-AUC | 9 | 1.3 | 1,277 | 120.1 |

- 6 of 8 test-1 autoencoders reached their best after 90+ minutes; they were still improving when the 2 h budget ended.
- The supervised CNN peaked at 1.3 minutes: it is limited by its 5,074 labelled bags, not by training time.

## Results (test split)

*Reviewed* = the 47 test matches with a cheater, where every player was checked by hand. *All* = all 119 test matches; the unreviewed ones count as legit. Intervals are 95% bootstrap over test matches (1,000 resamples).

| Model | Matches | Bags | Cheaters | PR-AUC | PR-AUC 95% CI | ROC-AUC | ROC-AUC 95% CI | Precision@50 | Precision@100 | Recall at 1% FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random guessing | Hand-checked only | 404 | 188 | 0.4653 |  | 0.5000 |  | 0.4653 | 0.4653 | 0.0100 |
| **Supervised CNN (trained on cheater labels)** | Hand-checked only | 404 | 188 | **0.8363** | 0.763–0.894 | 0.8565 | 0.810–0.898 | 0.94 | 0.88 | 0.1596 |
| Autoencoder (normal play only, earlier test-1 model) | Hand-checked only | 404 | 188 | 0.6768 | 0.594–0.758 | 0.6658 | 0.604–0.723 | 0.82 | 0.70 | 0.1436 |
| Simple baseline (per-player averages) | Hand-checked only | 404 | 188 | 0.8293 | 0.757–0.893 | 0.8568 | 0.810–0.898 | 0.92 | 0.87 | 0.1755 |
| Random guessing | All | 1,089 | 188 | 0.1726 |  | 0.5000 |  | 0.1726 | 0.1726 | 0.0100 |
| **Supervised CNN (trained on cheater labels)** | All | 1,089 | 188 | **0.6293** | 0.505–0.750 | 0.8917 | 0.855–0.924 | 0.72 | 0.71 | 0.0957 |
| Autoencoder (normal play only, earlier test-1 model) | All | 1,089 | 188 | 0.2991 | 0.209–0.412 | 0.6222 | 0.568–0.681 | 0.50 | 0.40 | 0.0479 |
| Simple baseline (per-player averages) | All | 1,089 | 188 | 0.6356 | 0.513–0.749 | 0.8969 | 0.860–0.928 | 0.72 | 0.72 | 0.1223 |

- **Random guessing** = the score from flagging players at random.
- **Supervised CNN** = `cnn_mil`, this run.
- **Autoencoder** = `ae_dil_1_32`, the best test-1 autoencoder (`runs/20261122-095255_dil_1_32`), never shown a cheater label; score = how badly it rebuilds the player's windows.
- **Simple baseline** = `logreg`, logistic regression on 18 numbers per player-match: the mean and spread of each of the 9 channels.
- **Hand-checked only** = the 47 test matches where every player was reviewed by hand. **All** = all 119 test matches, unreviewed players counted as legit.

### Premier test bags by match CS Rating tercile

44 Premier test matches, 404 bags. Single point estimates, no intervals (8–46 cheaters per band).

| Model | CS Rating | Bags | Cheaters | Chance PR-AUC | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Supervised CNN | 3,359–6,700 | 146 | 8 | 0.0548 | 0.5515 | 0.8170 |
| Autoencoder | 3,359–6,700 | 146 | 8 | 0.0548 | 0.0656 | 0.4212 |
| Simple baseline | 3,359–6,700 | 146 | 8 | 0.0548 | 0.5119 | 0.8279 |
| Supervised CNN | 6,700–11,319 | 127 | 14 | 0.1102 | 0.5535 | 0.7737 |
| Autoencoder | 6,700–11,319 | 127 | 14 | 0.1102 | 0.2499 | 0.6909 |
| Simple baseline | 6,700–11,319 | 127 | 14 | 0.1102 | 0.5863 | 0.7895 |
| Supervised CNN | 11,319–24,856 | 131 | 46 | 0.3511 | 0.8424 | 0.9394 |
| Autoencoder | 11,319–24,856 | 131 | 46 | 0.3511 | 0.5280 | 0.6647 |
| Simple baseline | 11,319–24,856 | 131 | 46 | 0.3511 | 0.8593 | 0.9540 |

### Yes / no at fixed cut-offs: supervised CNN vs autoencoder

**Script:** `python -m eval.mil_cutoffs runs/20261122-210637_cnn_mil --ae-run runs/20261122-095255_dil_1_32` · **Results:** `runs/20261122-210637_cnn_mil/test_cutoffs.jsonl`

Each model says "cheating" when its score is above a line. Each model gets its own lines, fixed on the val split before test was scored:

- **1% / 5% false alarms:** the line where 1% / 5% of val legit players are above it.
- **CNN 50% line:** the CNN says "yes" when its own estimate is over 50% (logit 0). On val, 11.9% of legit players are above it. The autoencoder has no probability, so it gets the line that puts the same share of val legit players above it (11.8%, the nearest it can get).

All 119 test matches (188 cheaters, 901 legit):

| Cut-off rule | Model | Cheaters caught | Legit wrongly accused | Real cheaters among "yes" |
| --- | --- | --- | --- | --- |
| 1% false alarms | Supervised CNN | 36/188 (19.1%) | 14/901 (1.6%) | 72.0% |
| 1% false alarms | Autoencoder | 5/188 (2.7%) | 5/901 (0.6%) | 50.0% |
| 5% false alarms | Supervised CNN | 106/188 (56.4%) | 50/901 (5.5%) | 67.9% |
| 5% false alarms | Autoencoder | 29/188 (15.4%) | 37/901 (4.1%) | 43.9% |
| CNN 50% line | Supervised CNN | 150/188 (79.8%) | 105/901 (11.7%) | 58.8% |
| CNN 50% line | Autoencoder | 53/188 (28.2%) | 102/901 (11.3%) | 34.2% |

Hand-checked test matches only (188 cheaters, 216 legit):

| Cut-off rule | Model | Cheaters caught | Legit wrongly accused | Real cheaters among "yes" |
| --- | --- | --- | --- | --- |
| 1% false alarms | Supervised CNN | 36/188 (19.1%) | 3/216 (1.4%) | 92.3% |
| 1% false alarms | Autoencoder | 5/188 (2.7%) | 0/216 (0.0%) | 100.0% |
| 5% false alarms | Supervised CNN | 106/188 (56.4%) | 17/216 (7.9%) | 86.2% |
| 5% false alarms | Autoencoder | 29/188 (15.4%) | 6/216 (2.8%) | 82.9% |
| CNN 50% line | Supervised CNN | 150/188 (79.8%) | 40/216 (18.5%) | 78.9% |
| CNN 50% line | Autoencoder | 53/188 (28.2%) | 19/216 (8.8%) | 73.6% |

- With the same false-alarm budget, the CNN catches 2.8–7.2× as many cheaters as the autoencoder (36 vs 5, 106 vs 29, 150 vs 53).
- The test false-alarm rates land close to the val targets (1.6% vs 1%, 5.5% vs 5%, 11.7% vs 11.9% for the CNN), so the val-fixed lines carry over.
- Legit players in hand-checked matches are accused more often by the CNN than its val target (18.5% at the 50% line). Players who share a match with a cheater look more suspicious to it.
- The hand-checked autoencoder rows at 1% rest on 5 "yes" answers; the 100% is 5 of 5.

## What the results say

- **The supervised CNN is far better than the autoencoder.** Reviewed PR-AUC 0.84 vs 0.68, all-matches PR-AUC 0.63 vs 0.30; the intervals don't overlap. Labels help a lot.
- **It does not beat the logistic-regression baseline.** On every row the two are within a few hundredths and their intervals overlap almost completely. Per-player means and standard deviations of the 9 channels already carry most of what the CNN finds. Under the proposal's rule, the CNN has not yet justified itself over the baseline.
- **Recall at 1% FPR is low for every model** (10–18%). At a strict false-alarm budget, most cheaters are still missed.
- **The model overfits fast.** Best at epoch 9; after that it memorises the training bags. The 2 h budget was mostly spent past the useful point.
- **Higher-rated Premier matches look easier**, but they also hold more cheaters (chance PR-AUC 0.35 vs 0.05), so the bands are not directly comparable.

## Limits

- One seed. No spread across seeds is known.
- Match-disjoint only: `Player_N` is a per-match slot, so the same person can be in train and test through different matches.
- Unreviewed matches are counted as all legit. Some of those players are probably cheaters, so the *all* numbers are a pessimistic bound.
- 44 Premier test matches, rated lower than train (median 10,226 vs 13,709). The tercile table is small.
- The attention weights are saved (`test_attention.parquet`) but not analysed here.
