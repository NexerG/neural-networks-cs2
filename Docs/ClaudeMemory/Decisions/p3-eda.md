# P3 part 3: exploratory data analysis (2026-12-01)

- **Purpose:** course P3 part 3 = EDA, following lecture slides `Docs/P4.pdf` (workflow slide 6). Lives in `reports/p3/p3_part3.ipynb` → `p3_part3.pdf`; numbers trace to its executed outputs, seed 0.
- **Course part 4** (user-pasted brief): own neural network, full training loop, export of results (metrics, losses, test checks), pipeline joined with earlier parts. Our models and their results go there, not in parts 2-3.

## Choices (user picked the recommended ones)
- **Train parts only:** CS2CD train (5,074 player-matches, 891 cheaters) for anything with labels; CSDS train (6,732) for skill. Val/test unseen; assert in the notebook.
- **Unit:** the 18 part-2 bag features (`eval.mil_eval.bag_features`). Per-tick `describe`/`corr` stay in part 1.
- **No models:** slides define EDA as before modelling. Left out: iForest/LOF/autoencoder outliers, Mahalanobis (a cheater share among outliers reads like a detector result), clustering, two-way ANOVA (needs statsmodels).
- **No ydata-profiling** (large dependency; slide 16 calls it orientation). t-SNE kept next to PCA.
- New pin: `scipy==1.18.1` (was only a scikit-learn dependency). No seaborn/statsmodels/umap.

## Method notes
- Normality tests per label group (both n < 5,000, so Shapiro-Wilk runs without subsampling). `stats.anderson(..., method="interpolate")`: p = 0.01 is the table floor.
- KDE bandwidth = slide 29's Silverman rule passed to `gaussian_kde` as a factor of the std (scipy's own "silverman" is a different formula).
- Skill: rating quartiles over CSDS player-matches with a known rating; eta squared reported because ANOVA's normality and independence fail (10 players per match share one rating).
- Same-(match, killer, kill tick) windows (CS2CD 51, CSDS 62) are multi-kills on one tick: killer channels identical, only `xhair_err`/`d_xhair_err` differ (checked outside the notebook).

## Findings (train)
| Finding | Number |
|---|---|
| Largest label gap | firing, KS D 0.6491; then `std_speed_2d` 0.4273, `mean_d_pitch` 0.3101 |
| Other aim features, KS D | ≤ 0.1902; tails differ more (extreme share `std_ang_jerk` 0.04938 vs 0.01315) |
| Rating explains | ≤ 0.02071 of any feature's variance (`std_ang_jerk`); firing/speed ≤ 0.00661 |
| Aim excess kurtosis | 56.01 to 338 |
| PCA | PC1 0.3483 (aim variability), PC2 0.1388 (firing vs speed); 9 components for 0.9016 |
| Rating known, CS2CD | cheaters 0.468, non-cheaters 0.2945 (MAR: number only in Premier matches) |
| No kill window | 476 of 5,550 player slots; 21 of 912 listed cheaters |

| ssg08 share of kill windows | cheaters 0.4556, non-cheaters 0.04764 |
| Window firing KS D | 0.4974 all weapons; ≤ 0.2759 within one weapon; 0.04652 / 0.05239 for ssg08 / awp |
| Window speed KS D | 0.2273 all weapons; 0.08643 to 0.2206 within weapon; cheaters faster with all 8 top weapons |

- **Weapon section** added at the user's go (3.4, after the label comparison): weapon mix by label and firing/speed per window within each of the 8 most used weapons; no p-values (windows of a player-match not independent). The firing gap is mostly weapon choice; the speed gap is not.
- Side check outside the notebook (not quoted in it): non-cheater median window firing is equal across folders (0.018229), so the folder does not explain the firing gap.
