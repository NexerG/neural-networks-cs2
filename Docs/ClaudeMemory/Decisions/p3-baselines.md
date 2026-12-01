# P3 part 2: default-setting baselines (2026-11-29)

- **Purpose:** course P3 part 2 — load, split, run standard models with default settings; their test results are the baseline our models are compared with. Lives entirely in `reports/p3/p3_part2.ipynb` (user chose this over a module writing `runs/<id>/`; deviates from CLAUDE.md §12 by choice). Numbers trace to that notebook's executed outputs, seed 0.
- **Part 1 / part 2 boundary (user rule):** nothing part 2 asks for (split, models) appears in part 1. Part 1's statistics now cover all used matches (970 CSDS, 793 CS2CD). The cheater vs non-cheater per-tick plot moved to part 2, train part only (user's pick; drawing it in part 1 on all data would look at test labels).
- **No final-model results in part 2 (user rule, 2026-12-01):** Supervised CNN, dil_1_32 fitted and dil_1_32 are not shown or named in part 2; its tables hold only chance and the baselines.

## Set-up
- Unit: CS2CD player-match bag (`train.train_mil.build_bags`). Features: 18 = per-bag mean and std of each channel over all windows and ticks (`eval.mil_eval.bag_features`, same as the class-balanced "simple baseline").
- Split: `data/cs2cd_split_manifest.json` loaded, not recomputed; no match in two parts asserted in the notebook. Player-matches train 5,074 / val 1,084 / test 1,089; cheaters 891 / 200 / 188. Val not scored (nothing tuned).
- Classifiers (scikit-learn 1.9.1 defaults, `random_state=0` where present), each behind a `StandardScaler` fit on train: LogisticRegression, KNeighborsClassifier, GaussianNB, RandomForestClassifier, HistGradientBoostingClassifier.
- Unsupervised: IsolationForest (default, seed 0) fit on CSDS train player-matches (6,732, no labels), score = −`score_samples` on CS2CD test. Counterpart of dil_1_32.
- Evaluation: test once; groups hand-checked (404 / 188 cheaters) and all (1,089 / 188); `eval.mil_eval.metrics` and `bootstrap` (1,000 match resamples; one seed-0 generator shared across models in notebook order). Our models' rows below are not in the notebook; they come from `test_eval.jsonl` (Supervised CNN and dil_1_32: `runs/20261122-210637_cnn_mil`; dil_1_32 fitted: `runs/20261125-163200_cnn_mil_ae_init`), same test bag and cheater counts.

## Results (test)
| Model | PR-AUC hand-checked | PR-AUC all | ROC-AUC all | Recall @1% FPR all |
|---|---|---|---|---|
| chance | 0.465 | 0.173 | 0.5 | 0.01 |
| Logistic regression | 0.830 | 0.640 | 0.893 | 0.133 |
| k-nearest neighbours | 0.774 | 0.569 | 0.847 | 0.0 |
| Naive Bayes | 0.747 | 0.508 | 0.865 | 0.037 |
| Random forest | 0.874 | 0.709 | 0.909 | 0.261 |
| Gradient boosting | 0.882 | 0.689 | 0.907 | 0.191 |
| IsolationForest | 0.502 | 0.279 | 0.730 | 0.021 |
| Supervised CNN | 0.836 | 0.629 | 0.892 | 0.096 |
| dil_1_32 fitted | 0.894 | 0.685 | 0.905 | 0.191 |
| dil_1_32 | 0.677 | 0.299 | 0.622 | 0.048 |

- Random forest and gradient boosting on 18 aggregates match or beat both CNNs; all 95% ranges overlap. The neural models have not beaten the default tree ensembles yet.
- Default logistic regression ≈ the class-balanced simple baseline (0.829 / 0.636).
- k-nearest neighbours scores take only 6 values (k = 5); recall at 1% FPR = 0 is probably a tie effect (not checked).
- IsolationForest is near chance on hand-checked matches, below dil_1_32 there (0.502 vs 0.677), close to it on all matches (0.279 vs 0.299).
