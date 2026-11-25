# Supervised CNN with attention pooling on CS2CD (2026-11-22)

- **Purpose:** the proposal's primary model, trained on CS2CD's per-player labels. Bag = one killer in one match (all their `kill_5s1s` windows); label = killer listed in `cheaters`. Compared on the same test bags with the `dil_1_32` autoencoder score and a logistic-regression baseline.

## Split (`data/split_cs2cd.py` → `data/cs2cd_split_manifest.json`, committed, built once)
- 70/15/15 over matches, seed 0, permuted separately within reviewed (`w`) and unreviewed (`n`) matches so each split has the same mix. Asserts disjoint.
- 793 matches with windows: train 555 (222 w / 333 n), val 119 (48 / 71), test 119 (47 / 72). Cheater bags: train 891/5,074 (17.6%), val 200/1,084 (18.5%), test 188/1,089 (17.3%).
- Premier matches: train 183, val 32, test 44. Test ranks are lower (median 10,226 vs train 13,709).
- **Match-disjoint only.** `Player_N` is a per-match slot; the same person can be in train and test through different matches (same limitation as CSDS).
- Training uses all matches; unreviewed bags count as legit (user's choice; ~3% probably mislabelled, per the CS2CD authors' sample).

## Model (`models/cnn_mil.py`, `CnnMil`)
- Window encoder = `CnnAutoencoder`'s encoder layers without the latent 1×1 (input conv → dilated stack → 3 stride-2 convs), then mean over time → `width` vector per window.
- Attention pooling: linear(width→attn_dim) → tanh → linear(→1), masked softmax over the bag. Weighted sum → linear → logit. Returns logits and per-window weights.
- Settings from test-1 `dil_1_32` (best CS2CD detector among the autoencoders): width 64, dilations [1, 2, 4, 8, 16, 32], Adam lr 1e-3. New: attn_dim 64, 32 bags per batch (padded to the longest in the batch).
- Rejected for now: starting from the `dil_1_32` autoencoder's encoder weights (would mix two questions). Run 2026-11-25: `cnn-mil-ae-init.md`.

## Training (`train/train_mil.py`, `configs/mil/cnn_mil.yaml`)
- BCE with logits, `pos_weight` = legit / cheater train bags (4,183 / 891 = 4.69). Focal loss not run.
- 2 h wall clock, checked at epoch end; `best.pt` = best val PR-AUC. Train/val windows and padded bag indices live on the GPU.
- Normalisation: per-channel mean/std from CS2CD train windows.

## Shortcut check (smoke run, 1 min, val split)
- Val ROC-AUC 0.906 overall, 0.896 within reviewed matches only (PR-AUC 0.893, chance 0.487). So the score is not mainly "which folder is this match from".
- Legit bags only, reviewed vs unreviewed match: ROC-AUC 0.588 (legit players in cheater matches score a little higher).
- Attention sums to 1 over real windows; a bag scored alone matches its in-batch score (−2.930 vs −2.931).

## Evaluation (`eval/mil_eval.py`)
- Test split used once with `best.pt`. Groups *reviewed* / *all*; PR-AUC, ROC-AUC, precision@50/100, recall at 1% FPR, chance row; 95% bootstrap intervals (1,000 resamples of test matches, seed 0); Premier CS Rating terciles.
- Baselines on the same test bags: `dil_1_32` autoencoder (mean window MSE per bag); logistic regression (class-balanced) on per-bag mean and std of each channel over all windows and ticks (18 features), fit on train bags.
- Per-window attention weights saved to `runs/<id>/test_attention.parquet`.

## Results (`runs/20261122-210637_cnn_mil`, seed 0, report `reports/stage3/cs2cd_cnn_report.md`)
- Best epoch 9 of 1,277 (81 s); train loss → 0 by the end, val PR-AUC falls from 0.718 to ~0.55–0.59. Overfits after ~20 epochs.
- Test PR-AUC (reviewed / all): cnn_mil 0.836 / 0.629; logreg 0.829 / 0.636; ae_dil_1_32 0.677 / 0.299. Chance 0.465 / 0.173.
- CNN ≈ logreg on every metric, intervals overlap → the CNN has not beaten the aggregate baseline yet. Both far above the AE.
- Recall at 1% FPR 0.10–0.18 for all models.

## Yes / no cut-offs (`eval/mil_cutoffs.py`, user's choice of rules)
- Rules: 1% and 5% val false alarms; CNN's own 50% line (logit 0, 11.9% val false alarms), with the AE given the line at the same val false-alarm share (user picked this over "50% false alarms"). Lines fixed on val legit bags, applied to test once.
- Test, all matches, cheaters caught: CNN 36 / 106 / 150 of 188; AE 5 / 29 / 53. Test false alarms near the val targets.
- `pos_weight` makes logit 0 an inflated "50%"; the line is not a calibrated probability.
