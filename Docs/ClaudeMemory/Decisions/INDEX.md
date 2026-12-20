# Decisions index

| Note | Settles |
|---|---|
| [kill-windows-v1.md](kill-windows-v1.md) | window anchor, span (5 s + 1 s), channels, round-reset cut, drop rules, shard format |
| [split-match-disjoint.md](split-match-disjoint.md) | split construction, dedup by match_date, why only match-disjoint, normalisation |
| [training-time-budget.md](training-time-budget.md) | wall-clock stopping, per-step budgets, run layout and logging, model shape |
| [cnn-mil-cs2cd.md](cnn-mil-cs2cd.md) | supervised CNN + attention pooling on CS2CD: split, model, loss, shortcut check, evaluation |
| [gru-mil.md](gru-mil.md) | supervised GRU + attention pooling on CS2CD, random start and from the GRU autoencoder's encoder: window vector, size, weight copy, results |
| [transformer.md](transformer.md) | Transformer autoencoder, Supervised Transformer, Transformer fitted: both-direction attention, sine/cosine positions, pre-norm, size matched to CNN base / GRU, smoke checks, results |
| [cnn-mil-ae-init.md](cnn-mil-ae-init.md) | supervised CNN started from the `dil_1_32` autoencoder's encoder: weight copy, CSDS norm stats, 30-min early stop, results |
| [p3-baselines.md](p3-baselines.md) | P3 part 2: default-setting scikit-learn baselines and IsolationForest on 18 bag aggregates; part 1 / part 2 boundary |
| [p3-eda.md](p3-eda.md) | P3 part 3: EDA on train-only bag features, no models, what was left out, findings, weapon check (firing gap = weapon choice); course part 4 scope |
| [p3-networks.md](p3-networks.md) | P3 part 4: our networks from saved runs, no new training, choice by val PR-AUC, rescoring checks, raw-match pipeline |
| [p3-package.md](p3-package.md) | P3 part 5: shared folder, what is copied and tracked, data included, licences, limits |
| [cs2cd-extraction.md](cs2cd-extraction.md) | CS2CD labelled check: not CSDS, label semantics, pitch/reset conventions, Premier-only rank, player-match metrics |
| [csgo-32hz-check.md](csgo-32hz-check.md) | CS:GO labelled check: 32 Hz 8-channel format, pitch flip, xhair approximation, player-level metrics |
| [raw-input-autoencoders.md](raw-input-autoencoders.md) | 4-min autoencoders on unscaled game values: aim channels unlearned, weak detection |
| [gru-autoencoder.md](gru-autoencoder.md) | GRU replacing test 3, forward-only direction, bottleneck matched to CNN base, no teacher forcing |
| [final-report.md](final-report.md) | final report: format, structure, headline counts vs secondary measures, simple-baseline counts in `mil_cutoffs`, figure script |
| [context-channels.md](context-channels.md) | 8 killer's-POV input channels (visibility, time on screen, hearing, wall/smoke kill, flashed, spread at shot): looked-up game values and sources, user's choices, recoil aim error dropped, 17 in / 9 out Transformer autoencoder |

## Mistakes
| Note | What |
|---|---|
| [../Mistakes/duplicate-matches-leak.md](../Mistakes/duplicate-matches-leak.md) | duplicate matches straddled the first split |
| [../Mistakes/orphan-shards-after-rollback.md](../Mistakes/orphan-shards-after-rollback.md) | shards made by rolled-back code |
