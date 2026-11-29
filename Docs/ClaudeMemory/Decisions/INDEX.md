# Decisions index

| Note | Settles |
|---|---|
| [kill-windows-v1.md](kill-windows-v1.md) | window anchor, span (5 s + 1 s), channels, round-reset cut, drop rules, shard format |
| [split-match-disjoint.md](split-match-disjoint.md) | split construction, dedup by match_date, why only match-disjoint, normalisation |
| [training-time-budget.md](training-time-budget.md) | wall-clock stopping, test 1/2/3 budgets, run layout and logging, model shape |
| [cnn-mil-cs2cd.md](cnn-mil-cs2cd.md) | supervised CNN + attention pooling on CS2CD: split, model, loss, shortcut check, evaluation |
| [cnn-mil-ae-init.md](cnn-mil-ae-init.md) | supervised CNN started from the `dil_1_32` autoencoder's encoder: weight copy, CSDS norm stats, 30-min early stop, results |
| [p3-baselines.md](p3-baselines.md) | P3 part 2: default-setting scikit-learn baselines and IsolationForest on 18 bag aggregates, results next to our models; part 1 / part 2 boundary |
| [cs2cd-extraction.md](cs2cd-extraction.md) | CS2CD labelled check: not CSDS, label semantics, pitch/reset conventions, Premier-only rank, player-match metrics |
| [csgo-32hz-check.md](csgo-32hz-check.md) | CS:GO labelled check: 32 Hz 8-channel format, pitch flip, xhair approximation, player-level metrics |
| [raw-input-autoencoders.md](raw-input-autoencoders.md) | 4-min autoencoders on unscaled game values: aim channels unlearned, weak detection |
| [gru-autoencoder.md](gru-autoencoder.md) | GRU replacing test 3, forward-only direction, bottleneck matched to CNN base, no teacher forcing |

## Mistakes
| Note | What |
|---|---|
| [../Mistakes/duplicate-matches-leak.md](../Mistakes/duplicate-matches-leak.md) | duplicate matches straddled the first split |
| [../Mistakes/orphan-shards-after-rollback.md](../Mistakes/orphan-shards-after-rollback.md) | shards made by rolled-back code |
