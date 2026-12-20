# Where things live

| Concept | Module / path | Notes |
|---|---|---|
| Raw data (CSDS, 1,215 folders = 1,041 distinct matches, Dec 2023) | `Scraper/kaggle/50GigDataset/csds/YYYY/MM/DD/<match_id>/` | one Parquet file per table, no extension; `csds` file in each dir is gzipped JSON bookkeeping; duplicates share `header.match_date` |
| Raw holdout (office, wingman) | `Scraper/kaggle/50GigDataset/holdout/` | not used |
| Per-tick channel maths | `features/channels.py` | `CHANNELS`, `kill_channels`, `eye_positions`, `view_vectors` |
| Kill-window extraction (50 GB pass) | `ingest/extract_windows.py` + `configs/extract.yaml` | resumable; log at `<out_dir>/extract.log` |
| Window shards (current: 5 s + 1 s) | `Scraper/kaggle/50GigDataset/windows/kill_5s1s/<match_id>.parquet` | not in Git; `kill_v1` = old 3 s windows; `kill_5s1s_orphan_teleport_run` = unused |
| Context channels (8, killer's POV) | `features/channels.py` | `CONTEXT_CHANNELS`, `context_channels`; definitions in `Decisions/context-channels.md` |
| Context window shards (17 channels) | `configs/extract_ctx.yaml`, `configs/extract_cs2cd_ctx.yaml` (`context: true`) → `.../windows/kill_5s1s_ctx/` | `x` = 384 × 17 (`CHANNELS` + `CONTEXT_CHANNELS`); meta + `penetrations`, `reaction_s`; not in Git |
| Split manifest | `data/split_manifest.json` (built by `data/split.py`, deduplicated) | committed; built once |
| Window loading, normalisation | `data/windows.py` | `load_split`, `fit_norm` |
| CNN autoencoder | `models/cnn_ae.py` | `CnnAutoencoder` |
| GRU autoencoder (forward-only) | `models/gru_ae.py` | `GruAutoencoder` |
| Transformer autoencoder | `models/tf_ae.py` | `TransformerAutoencoder`; `TickEncoder` shared with `TransformerMil`; `n_out` = channels reconstructed (first `n_out` of the input) |
| Transformer autoencoder on context windows | `configs/transformer/tf_ctx.yaml` | `data.context: true` (17 in), `model.n_out: 9`; loss and scores on the 9 `CHANNELS` only |
| Training loop, logging | `train/train_ae.py` | `python -m train.train_ae --config <yaml>`; `build_model` picks the model from `model.type` |
| Run configs | `configs/cnn_ae.yaml` (30-min pilot), `configs/test1/*.yaml` (2 h variants), `configs/gru/gru_base.yaml`, `configs/transformer/tf_base.yaml` | |
| Run outputs | `runs/<timestamp>_<config>/` | not in Git |
| Run summary tables (report numbers) | `eval/summarise_run.py` | `python -m eval.summarise_run runs/<id> ...`; evaluates `best.pt` on val |
| CS:GO labelled set (raw) | `Scraper/kaggle/cheaters/cheaters.npy`, `Scraper/kaggle/legit/legit.npy` | `(players, 30, 192, 5)`, 32 Hz |
| CS:GO → 32 Hz Parquet | `ingest/convert_csgo.py` + `configs/convert_csgo.yaml` → `Scraper/kaggle/csgo_32hz8/csgo.parquet` | columns `player, label, engagement, x` (192 × 8); not in Git |
| 32 Hz channel maths | `features/channels.py` | `CHANNELS_32HZ`, `channels_32hz`, `cs2_to_32hz`, `csgo_to_32hz` |
| 32 Hz training | `configs/csgo/cnn_32hz.yaml` | `data.rate_32hz: true` downsamples CS2 at load |
| CS:GO check | `eval/csgo_check.py` | `python -m eval.csgo_check runs/<id>`; writes `csgo_check.jsonl` |
| CS2CD raw (795 matches) | `Scraper/kaggle/CS2CD/{with,no}_cheater_present/<N>.{parquet,json}` | demoparser2 ticks + events; not in Git |
| CS2CD kill windows | `ingest/extract_cs2cd.py` + `configs/extract_cs2cd.yaml` → `Scraper/kaggle/CS2CD/windows/kill_5s1s/<w\|n><N>.parquet` | CSDS shard format + `cheater` column |
| CS2CD check | `eval/cs2cd_check.py` | `python -m eval.cs2cd_check --windows <dir> runs/<id> ...`; writes `cs2cd_check.jsonl` |
| CS2CD split manifest | `data/split_cs2cd.py` → `data/cs2cd_split_manifest.json` | committed; built once; match-disjoint, stratified by folder |
| Supervised MIL CNN | `models/cnn_mil.py` (`CnnMil`), `train/train_mil.py`, `configs/mil/cnn_mil.yaml` | `python -m train.train_mil --config configs/mil/cnn_mil.yaml` |
| Supervised MIL CNN from AE encoder | `configs/mil/cnn_mil_ae_init.yaml` | `paths.init_ae_run` copies the AE's encoder and norm stats (`load_ae_encoder`); `train.patience_min` = wall-clock early stop |
| Supervised MIL GRU | `models/gru_mil.py` (`GruMil`), `configs/mil/gru_mil.yaml` | `train_mil.build_mil` picks it from `model.type: gru` |
| Supervised MIL GRU from GRU AE encoder | `configs/mil/gru_mil_ae_init.yaml` | `load_ae_encoder` copies the GRU AE's `enc.*` |
| Supervised MIL Transformer | `models/tf_mil.py` (`TransformerMil`), `configs/mil/tf_mil.yaml` | `train_mil.build_mil` picks it from `model.type: transformer` |
| Supervised MIL Transformer from Transformer AE encoder | `configs/mil/tf_mil_ae_init.yaml` | `init_ae_run: runs/20261202-141830_tf_base`; `load_ae_encoder` copies `enc.*` |
| Same, from the context-channel AE | `configs/mil/tf_mil_ctx_ae_init.yaml` | `data.context: true` (17 in), `init_ae_run: runs/20261206-161033_tf_ctx`; `mil_eval` / `mil_cutoffs` take the channel count from the run's `norm_stats.json` |
| MIL test evaluation | `eval/mil_eval.py` | `python -m eval.mil_eval runs/<mil id> --ae-run runs/<ae id>`; writes `test_eval.jsonl`, `test_attention.parquet`; score key `cnn_mil`, `gru_mil` or `tf_mil` |
| MIL yes/no cut-offs vs AE | `eval/mil_cutoffs.py` | `python -m eval.mil_cutoffs runs/<mil id> --ae-run runs/<ae id>`; lines fixed on val; writes `test_cutoffs.jsonl`; CNN, GRU or Transformer runs (`build_mil`), key `cnn_mil` / `gru_mil` / `tf_mil`; simple baseline key `logreg` |
| Raw-input autoencoders | `configs/raw/*.yaml` (`data.raw: true`, 4 min) | norm_stats written as mean 0 / std 1 |
| Combined training report | `reports/stage3/training_runs_report.md` | every run, grouped by training length |
| GRU report | `reports/stage3/gru_report.md` | GRU autoencoder, Supervised GRU, GRU fitted, with the CNN counterparts' rows |
| Transformer report | `reports/stage3/transformer_report.md` | Transformer autoencoder, Supervised Transformer, Transformer fitted, against the best CNN and GRU of each kind |
| Final report | `reports/final/Final_report.docx` → `.pdf` | user edits the `.docx`; see `Decisions/final-report.md` |
| Final report figures and numbers | `reports/final/make_figures.py` → `reports/final/figures/*.png`, `reports/final/numbers.json` | `python -m reports.final.make_figures`; needs checkpoints, shards, CUDA |
| Setup and reproduction | `README.md` | model → config → `--ae-run` table |
| P3 part 5 (shared package) | `reports/p3/p3_part5/` (`main.py demo` / `evaluate`, `README.md`) | copies of code, runs, notebooks and windows, ignored by Git; copy again before uploading; see `Decisions/p3-package.md` |
| P3 part 5 (all parts in one PDF) | `reports/p3/p3_part5.ipynb` + the part 1-4 PDFs → `reports/p3/p3_part5.pdf` | notebook runs `main.py demo` and `evaluate`; how it is joined: `Decisions/p3-package.md` |
| P3 part 4 (own networks, from saved runs) | `reports/p3/p3_part4.ipynb` → `p3_part4.pdf` | same execute and print steps as part 1; trains nothing; needs checkpoints, both CS2CD shard sets, raw CS2CD, part 2's saved outputs, CUDA; extra print rule = grey box around printed source code, by cell id (add new `getsource` cells): `:is([id="cell-id=d17"], [id="cell-id=d19"], [id="cell-id=d21"], [id="cell-id=d25"], [id="cell-id=d27"], [id="cell-id=d36"]) .jp-OutputArea-output { background: #f5f5f5 !important; border: 1px solid #e0e0e0; padding: 6px !important; print-color-adjust: exact; box-decoration-break: clone; }` |
| P3 part 3 (EDA, lecture `Docs/P4.pdf`) | `reports/p3/p3_part3.ipynb` → `p3_part3.pdf` | same execute and print steps as part 1; train parts only; reads CS2CD event JSONs for raw rating and cheater lists |
| P3 part 2 (default-setting baselines) | `reports/p3/p3_part2.ipynb` → `p3_part2.pdf` | same execute and print steps as part 1; results only in the notebook, no `runs/` dir |
| P3 part 1 (data first look) | `reports/p3/p3_part1.ipynb` → `p3_part1.pdf` | `.venv` `python -m nbconvert --to notebook --execute --inplace`; PDF = nbconvert HTML + print `<style>` before `</head>` (`@page` A4 landscape 10 mm; print: body zoom 0.85, overflow visible on `.jp-Cell, .jp-OutputArea-output, .jp-RenderedHTMLCommon` only (on `*` Edge shrinks pages to ~2/3), `pre-wrap` on `pre`, img max-height 180 mm) + Edge headless `--no-pdf-header-footer --print-to-pdf` |
| Environment | `.venv` (Python 3.13), `requirements.txt` | torch from the cu128 index |
| VU MIF HPC (V100) | `train/slurm_train_ae.sh`, `train/slurm_train_mil.sh`, `requirements-hpc.txt` | torch cu126 build for sm_70; recipe in `Patterns/run-on-mif-hpc.md` |

## CSDS columns used
| Table | Columns |
|---|---|
| `player_vector` | tick, player_id_fixed, x_pos, y_pos, z_pos, phi_ang, theta_ang, duck_amount |
| `player_death` | round, tick, player_id_fixed (victim), attacker_id_fixed, player/attacker_team_code, weapon_name, is_headshot |
| `weapon_fire` | tick, player_id_fixed |
| `header` | map_name, tick_rate, t_/ct_starters_avg_rank, match_date (dedup key) |
| `round_state` | tick, event_type (`round_start` = reset tick for the window cut) |

- `player_id_fixed` = per-match slot 1..10, stable within a match, no identity across matches.
- `theta_ang` = yaw (deg); `phi_ang` = 90 − pitch elevation (deg).
- `player_vector` rows every tick while alive; within a round, missing ticks are mostly single; a `round` label can carry over past a respawn.
