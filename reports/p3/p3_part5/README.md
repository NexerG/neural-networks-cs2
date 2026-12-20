# Detecting cheaters in Counter-Strike 2 matches

Project part 5, *Data Analysis (2026)*, Vilnius University. Author: Gytis Mockevičius.

The program reads one recorded match and gives every player a cheating score from 0 to 1:

1. **Cut.** The match is cut into kill windows: 384 ticks (5 s before and 1 s after a kill) with 9 values per tick that describe the killer's aim, movement and shooting.
2. **Encode.** A network (CNN, GRU or Transformer) turns each window into one short vector.
3. **Pool.** An attention layer weighs the kills of one player in one match and adds them up.
4. **Score.** One linear layer gives the score.

The score ranks players for a human to review. It is not a probability and not proof of cheating.

## Quick start

Python 3.13 is needed. Run everything from this folder.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py demo
python main.py evaluate
```

On Linux or macOS the second line is `source .venv/bin/activate`.

`requirements.txt` installs PyTorch for NVIDIA GPUs (CUDA 12.8). `main.py` also works on a processor alone. If that PyTorch build cannot be installed, delete the first line of `requirements.txt` and change `torch==2.11.0+cu128` to `torch==2.11.0`.

### Demo

`python main.py demo` takes the raw match file `w101`, cuts its windows, and prints each player's score, whether the score is above the 5% line, and the true label. The 5% line is the score that 5% of the non-cheaters in the validation part exceed. Below that it lists the kills that weighed most for the highest-scored player. The match is from the test part, so no network was trained on it.

Expected scores for the default network, Transformer fitted:

| Player slot | Kills used | Cheating score | Above the 5% line | Label |
|---|---|---|---|---|
| 2 | 5 | 0.909 | yes | cheater |
| 4 | 10 | 0.584 | no | cheater |
| 7 | 7 | 0.458 | no | non-cheater |
| 1 | 6 | 0.379 | no | non-cheater |
| 8 | 1 | 0.354 | no | non-cheater |
| 5 | 36 | 0.317 | no | cheater |
| 10 | 4 | 0.236 | no | non-cheater |
| 6 | 5 | 0.182 | no | non-cheater |
| 9 | 19 | 0.110 | no | cheater |
| 3 | 13 | 0.044 | no | non-cheater |

Another network: `python main.py demo --model "Supervised GRU"`. `python main.py demo -h` lists the names.

Another match: download CS2CD (see Data), put the match's `.json` and `.parquet` files in the same folder as `101`, and run `python main.py demo --match w<number>`. `w` is a match from `with_cheater_present`, `n` one from `no_cheater_present`.

### Evaluation

`python main.py evaluate` rebuilds the eight networks from their saved weights, scores the test part (1,089 player-matches, 188 of them cheaters) and prints each PR-AUC next to the saved one. On an NVIDIA GPU (RTX 3080) the two agreed to 4 decimals. On a processor, rounding differs slightly: GRU fitted gave 0.636 instead of 0.638 on all matches, and the other seven agreed to 4 decimals. The command changes no files.

| Network | Run folder in `runs/` | PR-AUC, hand-checked | PR-AUC, all |
|---|---|---|---|
| Supervised CNN | `20261122-210637_cnn_mil` | 0.836 | 0.629 |
| Supervised CNN, unscaled inputs | `20261123-005226_cnn_mil` | 0.849 | 0.661 |
| dil_1_32 fitted | `20261125-163200_cnn_mil_ae_init` | 0.894 | 0.685 |
| Supervised GRU | `20261201-162513_gru_mil` | 0.898 | 0.711 |
| GRU fitted | `20261201-165725_gru_mil_ae_init` | 0.853 | 0.638 |
| Supervised Transformer | `20261201-184735_tf_mil` | 0.894 | 0.708 |
| Transformer fitted | `20261202-162647_tf_mil_ae_init` | 0.902 | 0.712 |
| Transformer fitted, context channels | `20261206-203901_tf_mil_ctx_ae_init` | 0.931 | 0.736 |

PR-AUC measures how well cheaters are ranked above non-cheaters; higher is better. A random order gives 0.465 on the hand-checked matches and 0.173 on all. *Hand-checked* are the test matches whose players were labelled by hand. In the other matches nobody was checked, and all players count as non-cheaters. The baselines of part 2 are in `reports/p3/p3_part2.ipynb`.

## Folders

| Path | Content |
|---|---|
| `main.py` | demo and evaluation |
| `features/` | the values computed for every tick |
| `ingest/` | raw match files to kill windows |
| `data/` | loading the windows; the saved train, validation and test match lists |
| `models/` | the CNN, GRU and Transformer networks and autoencoders |
| `train/` | training loops |
| `eval/` | test results, yes/no lines, autoencoder checks |
| `configs/` | settings of every training run |
| `runs/` | settings, scaling values, logs, metrics and best weights of the 8 networks and 11 autoencoders |
| `reports/p3/` | notebooks and PDFs of project parts 1 to 5; `p3_part5.pdf` holds all parts in one document |
| `Scraper/kaggle/` | the kill windows and one raw match |

## Train the networks again

Training needs an NVIDIA GPU. The logs show at most 4.1 GB of GPU memory in use. Each command writes a new folder `runs/<date>-<time>_<config name>/`.

```
python -m train.train_mil --config configs/mil/tf_mil_ae_init.yaml
```

Networks, trained on the cheater labels of CS2CD with `train.train_mil`:

| Network | Config | Starts from autoencoder | Training time |
|---|---|---|---|
| Supervised CNN | `configs/mil/cnn_mil.yaml` | | 2:00 h |
| Supervised CNN, unscaled inputs | `configs/raw/cnn_mil.yaml` | | 4 min |
| dil_1_32 fitted | `configs/mil/cnn_mil_ae_init.yaml` | dil_1_32 | 32 min |
| Supervised GRU | `configs/mil/gru_mil.yaml` | | 32 min |
| GRU fitted | `configs/mil/gru_mil_ae_init.yaml` | GRU autoencoder | 48 min |
| Supervised Transformer | `configs/mil/tf_mil.yaml` | | 33 min |
| Transformer fitted | `configs/mil/tf_mil_ae_init.yaml` | Transformer autoencoder | 34 min |
| Transformer fitted, context channels | `configs/mil/tf_mil_ctx_ae_init.yaml` | Transformer autoencoder, context channels | 33 min |

Autoencoders, trained on CSDS without labels with `train.train_ae`:

| Autoencoder | Config | Run folder in `runs/` | Training time |
|---|---|---|---|
| base | `configs/test1/base.yaml` | `20261120-174513_base` | 2:00 h |
| width32 | `configs/test1/width32.yaml` | `20261120-194845_width32` | 2:00 h |
| width128 | `configs/test1/width128.yaml` | `20261121-134031_width128` | 2:00 h |
| latent8 | `configs/test1/latent8.yaml` | `20261121-154536_latent8` | 2:00 h |
| latent32 | `configs/test1/latent32.yaml` | `20261121-192648_latent32` | 2:00 h |
| dil_1_2 | `configs/test1/dil_1_2.yaml` | `20261121-215530_dil_1_2` | 2:00 h |
| dil_1_32 | `configs/test1/dil_1_32.yaml` | `20261122-095255_dil_1_32` | 2:00 h |
| lr3e-4 | `configs/test1/lr3e-4.yaml` | `20261122-121755_lr3e-4` | 2:00 h |
| GRU autoencoder | `configs/gru/gru_base.yaml` | `20261201-141521_gru_base` | 1:46 h |
| Transformer autoencoder | `configs/transformer/tf_base.yaml` | `20261202-141830_tf_base` | 2:00 h |
| Transformer autoencoder, context channels | `configs/transformer/tf_ctx.yaml` | `20261206-161033_tf_ctx` | 3:48 h |

The times are from an RTX 3080, and from a Tesla V100 for the two context-channel runs.

Training stops on the clock, so a new run will not give exactly the same numbers even though the seed is fixed at 0. The saved weights in `runs/` are the ones behind the reported results.

A fitted network starts from the autoencoder run named in `paths.init_ae_run` of its config. After training a new autoencoder, put its folder name there.

Full test results of a run, including the simple baseline and the autoencoder next to it:

```
python -m eval.mil_eval runs/<network run> --ae-run runs/<autoencoder run>
python -m eval.mil_cutoffs runs/<network run> --ae-run runs/<autoencoder run>
python -m eval.cs2cd_check --windows Scraper/kaggle/CS2CD/windows/kill_5s1s runs/<autoencoder run>
```

Use `kill_5s1s_ctx` for the autoencoder with context channels. These commands need a GPU and write their result files into the run folder, replacing the saved ones.

## Run the notebooks

```
cd reports/p3
python -m nbconvert --to notebook --execute --inplace p3_part2.ipynb
```

| Notebook | Content | Needs besides this folder |
|---|---|---|
| `p3_part1.ipynb` | first look at the data | runs as it is; the counts of raw match files show only what is in this folder unless the raw CSDS and CS2CD are downloaded |
| `p3_part2.ipynb` | default baselines | nothing |
| `p3_part3.ipynb` | data analysis | the `.json` files of CS2CD |
| `p3_part4.ipynb` | the networks | an NVIDIA GPU |
| `p3_part5.ipynb` | the demonstration and evaluation above | nothing |

Part 4 reads the result tables saved in `p3_part2.ipynb`.

## Data

| Set | Use | Source | Licence |
|---|---|---|---|
| CS2CD, 795 matches with cheater labels | networks, baselines, all test results | [Hugging Face](https://huggingface.co/datasets/CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection), M. M. Z. Loo and G. Lužkov, doi:10.57967/hf/5654 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CSDS, 1,215 match folders without labels | autoencoders | [Kaggle](https://www.kaggle.com/datasets/billpureskillgg/cs2-2023-11-23), PureSkill.gg | [CC BY-NC-SA 4.0](https://docs.pureskill.gg/datascience/adx/cs2/csds/) |

Data provided by PureSkill.gg.

This folder holds the kill windows cut from both sets and one unchanged raw CS2CD match. The CSDS windows are shared under the same licence, CC BY-NC-SA 4.0: no commercial use. Players appear only as a slot number within a match; there are no account numbers or names.

| Folder under `Scraper/kaggle/` | Content | Size |
|---|---|---|
| `CS2CD/windows/kill_5s1s/` | CS2CD windows, 9 values per tick | 1.1 GB |
| `CS2CD/windows/kill_5s1s_ctx/` | the same with 8 context channels (what the killer could see and hear) | 1.1 GB |
| `50GigDataset/windows/kill_5s1s/` | CSDS windows, 9 values per tick | 1.8 GB |
| `50GigDataset/windows/kill_5s1s_ctx/` | the same with 8 context channels | 1.9 GB |
| `CS2CD/with_cheater_present/` | raw match 101 for the demo | 60 MB |

To cut the windows again from the raw data, put the CSDS match folders in `Scraper/kaggle/50GigDataset/csds/` and the two CS2CD folders in `Scraper/kaggle/CS2CD/`, delete the window folders (existing files are skipped), and run:

```
python -m ingest.extract_windows --config configs/extract.yaml
python -m ingest.extract_windows --config configs/extract_ctx.yaml
python -m ingest.extract_cs2cd --config configs/extract_cs2cd.yaml
python -m ingest.extract_cs2cd --config configs/extract_cs2cd_ctx.yaml
```

The train, validation and test match lists are fixed in `data/split_manifest.json` (CSDS) and `data/cs2cd_split_manifest.json` (CS2CD). No match is in two parts.
