# Final report (2026-12-06)

- **Guideline:** `Docs/Preparation_for_final_report.pdf` (deadline 14 Dec 2026): numbered and captioned figures and tables, all referenced in the text, figure captions below, table titles above, justified body, concise, 11 required items.
- **User's choices:** no interim feedback was received; Word `.docx` exported to PDF; Claude drafts every section short and the user rewrites it; only completed runs appear, nothing planned but not run is listed; P3 notebooks and their numbers stay out; "less tables, more diagrams".
- **Headline result = yes/no counts** (cheaters caught of 188, legit accused of 901, hand-checked legit accused of 216) at lines fixed on val (1% and 5% of val legit above the line). PR-AUC, ROC-AUC, precision@k and recall@1% FPR are secondary: two figures (PR-AUC with intervals) plus appendix Table 3.
- **Simple baseline gets counts too:** `eval/mil_cutoffs.py` fits the same logistic regression as `mil_eval` (class-balanced, per-bag channel mean and std, train bags) and applies the same val-fixed lines; key `logreg`. Re-run on the 7 supervised/fitted runs; existing rows unchanged.

## Files
| File | What |
|---|---|
| `reports/final/make_figures.py` | `python -m reports.final.make_figures`: 17 figures to `reports/final/figures/` and every quoted number to `reports/final/numbers.json`. Needs checkpoints, window shards and CUDA; ~35 s |
| `reports/final/Final_report.docx` / `.pdf` | generated once from `numbers.json` by a docx-js script outside the repo, TOC updated and PDF exported through Word; the user edits the `.docx` from here on |
| `README.md` | setup, data sources, reproduction commands, model → config → `--ae-run` table |

## Structure
- 1 task and RQs (three model types described, no results), 2 data, 3 protocol, 4 variants, 5 hyperparameters and overfitting, 6 results, 7 comparison, 8 compute, 9 discussion, 10 conclusions, 11 code, 12 AI declaration (draft for the user to verify), references, appendix A (Table 3 ranking measures, Table 4 own 50% lines).
- 16 figures, 4 tables. Model names exactly as in the run reports.
- Title page (user, 2026-12-07): VU MIF thesis-template layout (logo, uppercase university/faculty/institute lines, title, work type, right-aligned author + VU e-mail + lecturer, Vilnius/year at the bottom), in English; author "Gytis Mockevičius".
- Captions (user, 2026-12-07): every "Figure N." / "Table N." name is at most 10 words, label included. The detailed explanation is a justified body paragraph placed directly after the figure's caption or directly after the table.
- Figure changes (user, 2026-12-13):
  - Unscaled-input autoencoder figure and sentence removed from the `.docx` and `.pdf` only; `make_figures.py`, `numbers.json` and `raw_inputs.png` still have them, so the script writes 17 images and the report uses 16.
  - Figure 11 (`headline.png`): rank by cheaters caught at the 5% line after each model name; red box = most cheaters caught (123, tie of dil_1_32 fitted and Transformer fitted), purple box = fewest legit accused (27, Transformer fitted, context channels). 5% line chosen because at 1% the fewest accused is the 17-channel baseline (0), which catches only 7.
  - PR-AUC figure split: Figure 12 hand-checked (`pr_auc_checked.png`), Figure 13 all test matches (`pr_auc_all.png`).
  - Figure 14 (`terciles.png`): shares in percent, axes labelled, bands named lowest / middle / highest third. The text under it explains the totals: 44 of 119 test matches are Premier with a numeric rating (404 of 1,089 player-matches, 68 of 188 cheaters); thirds are cut by match while bars count players with ≥ 1 kill window, so 146 / 127 / 131. Same size as the hand-checked group (404, 188 cheaters) by coincidence. "About 15" matches per third: the cut implies 15 / 14 / 15, not confirmed on the windows.
  - Graph wording is always "higher is better" / "lower is better". Training loss gets neither: near zero means overfitting.
  - Section 7 training regime also gives legit accused per regime: near the autoencoders' counts because every line passes the same share of val legit players.
- Discussion states: one seed per model; 1% line on hand-checked test ≈ 2 legit players; dil_1_32 was chosen by the CS2CD check over all 795 matches, which include the later test split; match-disjoint only; radar-based visibility (~21% teammate spotting on CS2CD); cheaters concentrate in high-rated matches.
