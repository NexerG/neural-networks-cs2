# P3 part 5: shared package (2026-12-20)

- **Purpose:** course P3 part 5 — working demonstration plus everything needed to recreate results. `reports/p3/p3_part5/`, compressed by the user and uploaded to the university OneDrive.

- **Course:** the P3 reports are for the course *Data Analysis*, not *Artificial Neural Networks* (user, 2026-12-20). The stage and final reports stay with *Artificial Neural Networks*.
- **Upload link:** in `p3_part5.ipynb` and on the contents page of the combined PDF, under the author.

## Choices
- Same folder layout as the repo, code, configs, runs and notebooks copied unchanged. Saved run configs hold data paths, so `Scraper/kaggle/...` stays.
- Git tracks only `main.py`, `README.md`, `requirements.txt`; copies and data are ignored. **The copies go stale when the repo code or the part 1-4 notebooks change: copy again before uploading.**
- All four window sets (6 GB), so autoencoders can be retrained without the 50 GB download. The 17-channel shards contain the 9 channels, but both are shipped because configs and loaders expect separate folders.
- One raw match (`w101`, test part), the same example as part 4.
- `main.py` runs on CPU or GPU; training and the `eval/` scripts stay GPU-only (unchanged code).
- `main.py evaluate` writes nothing; the `eval/` scripts replace saved result files.
- `last.pt` left out; `best.pt` of 8 networks + 11 autoencoders included.

## Combined PDF (`reports/p3/p3_part5.pdf`)
- Contents page, then the part 1-4 PDFs unchanged, then part 5 (`p3_part5.ipynb`, printed like part 1). Part 5 was first at one point; the user moved it to the end because it looked bad (2026-12-20).
- Only P3 parts; the stage and final reports are not in it.
- Joined with `pymupdf` from the system Python (not in `requirements.txt`): page numbers stamped bottom right, bookmarks and contents links from the notebooks' markdown headings. The joining script was temporary. **Join again after any part PDF changes.**

## Licences
- CS2CD: CC BY 4.0 (dataset page). Raw match and windows shared with attribution.
- CSDS: CC BY-NC-SA 4.0 (PureSkill.gg docs page, which does not mention the Kaggle sample; the Kaggle page's own licence field was not readable). README carries "Data provided by PureSkill.gg."; the docs also ask to be told about published derived content.

## Stated limits
- Retraining stops on wall-clock time, so numbers differ from the saved runs.
- Notebook 3 needs the CS2CD event files; notebook 1's raw-file counts need the raw downloads.
