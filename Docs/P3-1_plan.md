# P3-1 report plan (not started)

Status: plan only, waiting for go. Nothing below has been built.

## What P3-1.pdf is

The course's worked example of **project part 1**, exported from a Jupyter notebook:
1. Dataset choice and a short description.
2. Imports, parameters, paths, a file-exists check.
3. A first look at the data: `head()`, `shape`, list of columns.
4. Histograms, a scatter, `unique()`, `describe()`, `corr()`.
5. Ends with "Predict: target from X, Y".

It has no models and no results.

## Plan: our part 1, same section layout

### New files
- `reports/p3/p3_part1.ipynb`: run top to bottom, outputs kept.
- `reports/p3/p3_part1.pdf`: made from the notebook. There's no LaTeX or pandoc on the main PC, so the route is `jupyter nbconvert --to html --execute`, then Edge headless `--print-to-pdf`. The PDF will look like a web page, not like P3-1's LaTeX layout.

### Changed files
- `requirements.txt`: add pinned `matplotlib`, `nbconvert`, `ipykernel`. None of them is in `.venv` now.
- `docs/ClaudeMemory/Context/where-things-live.md`: one new row for the notebook.

### Notebook sections, numbered like P3-1

| Section | Content |
|---|---|
| 1.1 Dataset | CSDS ("50GigDataset", Kaggle) as the main set, CS2CD as the labelled set. URLs `[TO FILL]` unless given |
| 1.2 Important | Short description. Only facts that a cell further down prints |
| 1.2.1 Imports | os, json, yaml, numpy, pandas, matplotlib, pyarrow; existing `data.windows.load_split`, `features.channels.CHANNELS` |
| 1.2.2 Parameters | figure size (12, 8); paths from `configs/extract.yaml`, `configs/extract_cs2cd.yaml` and both split manifests |
| 1.2.3 File check | `os.path.exists` on both window folders and both manifests; shard count in each |
| 1.2.4 CSDS data | see list below |
| 1.2.5 CS2CD data | see list below |
| 2 Predict | cheater, a label per player-match, from its bag of kill windows (384 ticks × 9 channels). One line on the unsupervised route: autoencoder reconstruction error as an anomaly score, trained on CSDS |

**1.2.4 CSDS data**
- Window metadata from every shard, without `x`: `head()`, `shape`, list of columns.
- Histograms: average rank per match (rank > 0), windows per match.
- Map and weapon `unique()` and counts; headshot rate.
- One window as a 384 × 9 table and as a plot of the 9 channels, kill marked at tick 320.
- `describe()` of the 9 channels over train-split ticks.
- `corr()` of the 9 channels; scatter of `d_yaw` against `ang_speed` on 2,000 windows sampled with seed 0.
- Average `ang_speed` and median `xhair_err` against ticks-from-kill.

**1.2.5 CS2CD data**
- The same first look as for CSDS.
- Label counts per window and per player-match.
- The same per-tick averages, cheater vs non-cheater, on the CS2CD **train split only**.

### Left out
- The CS:GO set.
- Model results (P3-1 part 1 has none).
- Any new feature definitions.

### Leakage
- Channel statistics and label comparisons use train splits only.
- Counts of maps, ranks and weapons cover all matches, as `reports/stage3/data_processing.md` already does.

### Subagents
None. Every step is a choice about what to show.

### Steps and checks
```
1. Install and pin matplotlib, nbconvert, ipykernel
2. Write the notebook
3. Run it with nbconvert --execute → HTML → PDF via Edge
4. → end: runs with no errors; train split shows 679 matches / 86,481 windows, matching
   data/split_manifest.json; every number in the text appears in a cell output; all figures in the PDF
```

## Open questions
- **Scope:** stop at part 1 like P3-1 (recommended), or add a results section that reads the runs' `*.jsonl` files (best val MSE per autoencoder, CS2CD PR-AUC of the CNN vs the autoencoder)?
- **Format:** notebook + PDF as above (recommended), or a markdown report like the other stage-3 reports, with PNG figures from a script (needs only matplotlib)?
- **CLAUDE.md:** "notebooks are for looking" fits an exploratory notebook, but this one produces numbers that get quoted. It stays out of the import path and only calls existing modules.
- **Dataset URLs:** Kaggle (CSDS) and Hugging Face (CS2CD) links, or leave `[TO FILL]`.
- **Location:** `reports/p3/`, or `reports/stage3/`?

## On another PC
- The data (`Scraper/kaggle/...` window shards, about 1.8 GB for CSDS) and `.venv` are not in Git, so the notebook only runs where they exist.
- Edge headless is the PDF route on Windows; another OS needs a different HTML → PDF step.
