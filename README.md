# Detecting anomalous player behavior in Counter-Strike 2 match demos

Practical assignment, *Artificial Neural Networks (2026)*, Vilnius University. The final report is
`reports/final/Final_report.pdf`.

Kill windows (5 s before + 1 s after a kill, 384 ticks, killer's view) are scored per player-match by
autoencoders trained on unlabelled CSDS, by supervised attention-pooled models trained on CS2CD labels,
and by fitted models that start from an autoencoder's encoder. Each is built as a dilated 1D CNN, a GRU
and a Transformer.

## Setup

Python 3.13 and an NVIDIA GPU (the runs used an RTX 3080 10 GB and a Tesla V100 32 GB).

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`requirements-hpc.txt` is the same set with the CUDA 12.6 torch build, for the VU MIF HPC
(`train/slurm_train_ae.sh`, `train/slurm_train_mil.sh`).

## Data (not in the repository)

| Set | Source | Expected path |
|---|---|---|
| CSDS | Kaggle, `billpureskillgg/cs2-2023-11-23` | `Scraper/kaggle/50GigDataset/csds/` |
| CS2CD | Hugging Face, `CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection` | `Scraper/kaggle/CS2CD/` |

Paths are set in `configs/extract*.yaml`.

## Reproduce

1. Kill windows (9 channels; the `_ctx` configs add the 8 context channels):
   ```
   python -m ingest.extract_windows --config configs/extract.yaml
   python -m ingest.extract_windows --config configs/extract_ctx.yaml
   python -m ingest.extract_cs2cd --config configs/extract_cs2cd.yaml
   python -m ingest.extract_cs2cd --config configs/extract_cs2cd_ctx.yaml
   ```
2. Splits are committed (`data/split_manifest.json`, `data/cs2cd_split_manifest.json`) and are not rebuilt.
   `python -m data.split --config configs/extract.yaml` and
   `python -m data.split_cs2cd --windows <CS2CD windows dir>` refuse to overwrite them.
3. Train. Every run writes `runs/<timestamp>_<config name>/`; seed 0 throughout.
   ```
   python -m train.train_ae --config <autoencoder config>
   python -m train.train_mil --config <supervised or fitted config>
   ```
   A fitted config names its autoencoder run in `paths.init_ae_run`; update it if you retrain.
4. Evaluate:
   ```
   python -m eval.cs2cd_check --windows Scraper/kaggle/CS2CD/windows/kill_5s1s runs/<autoencoder run>
   python -m eval.mil_eval runs/<supervised run> --ae-run runs/<autoencoder run>
   python -m eval.mil_cutoffs runs/<supervised run> --ae-run runs/<autoencoder run>
   ```
5. Figures and the numbers used in the report: `python -m reports.final.make_figures` (needs the run
   folders with their checkpoints and the window shards).

## Models in the report

| Model | Config | Autoencoder for `--ae-run` |
|---|---|---|
| base, width32, width128, latent8, latent32, dil_1_2, dil_1_32, lr3e-4 | `configs/test1/<name>.yaml` | |
| GRU autoencoder | `configs/gru/gru_base.yaml` | |
| Transformer autoencoder | `configs/transformer/tf_base.yaml` | |
| Transformer autoencoder, context channels | `configs/transformer/tf_ctx.yaml` | |
| Supervised CNN | `configs/mil/cnn_mil.yaml` | dil_1_32 |
| dil_1_32 fitted | `configs/mil/cnn_mil_ae_init.yaml` | dil_1_32 |
| Supervised GRU | `configs/mil/gru_mil.yaml` | GRU autoencoder |
| GRU fitted | `configs/mil/gru_mil_ae_init.yaml` | GRU autoencoder |
| Supervised Transformer | `configs/mil/tf_mil.yaml` | Transformer autoencoder |
| Transformer fitted | `configs/mil/tf_mil_ae_init.yaml` | Transformer autoencoder |
| Transformer fitted, context channels | `configs/mil/tf_mil_ctx_ae_init.yaml` | Transformer autoencoder, context channels |

The simple baseline (logistic regression on per-player channel means and standard deviations) is fit
inside `eval.mil_eval` and `eval.mil_cutoffs`. Committed run files: `config.yaml`, `train.log`,
`metrics.jsonl`, `norm_stats.json` and the evaluation `.jsonl` files; checkpoints are not committed.
