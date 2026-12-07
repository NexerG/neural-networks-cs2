# Final report (2026-12-06)

- **Guideline:** `Docs/Preparation_for_final_report.pdf` (deadline 14 Dec 2026): numbered and captioned figures and tables, all referenced in the text, figure captions below, table titles above, justified body, concise, 11 required items.
- **User's choices:** no interim feedback was received; Word `.docx` exported to PDF; Claude drafts every section short and the user rewrites it; only completed runs appear, nothing planned but not run is listed; P3 notebooks and their numbers stay out; "less tables, more diagrams".
- **Headline result = yes/no counts** (cheaters caught of 188, legit accused of 901, hand-checked legit accused of 216) at lines fixed on val (1% and 5% of val legit above the line). PR-AUC, ROC-AUC, precision@k and recall@1% FPR are secondary: one figure (PR-AUC with intervals) plus appendix Table 3.
- **Simple baseline gets counts too:** `eval/mil_cutoffs.py` fits the same logistic regression as `mil_eval` (class-balanced, per-bag channel mean and std, train bags) and applies the same val-fixed lines; key `logreg`. Re-run on the 7 supervised/fitted runs; existing rows unchanged.

## Files
| File | What |
|---|---|
| `reports/final/make_figures.py` | `python -m reports.final.make_figures`: 16 figures to `reports/final/figures/` and every quoted number to `reports/final/numbers.json`. Needs checkpoints, window shards and CUDA; ~35 s |
| `reports/final/Final_report.docx` / `.pdf` | generated once from `numbers.json` by a docx-js script outside the repo, TOC updated and PDF exported through Word; the user edits the `.docx` from here on |
| `README.md` | setup, data sources, reproduction commands, model → config → `--ae-run` table |

## Structure
- 1 task and RQs (three model types described, no results), 2 data, 3 protocol, 4 variants, 5 hyperparameters and overfitting, 6 results, 7 comparison, 8 compute, 9 discussion, 10 conclusions, 11 code, 12 AI declaration (draft for the user to verify), references, appendix A (Table 3 ranking measures, Table 4 own 50% lines).
- 16 figures, 4 tables. Model names exactly as in the run reports.
- Title page (user, 2026-12-07): VU MIF thesis-template layout (logo, uppercase university/faculty/institute lines, title, work type, right-aligned author + VU e-mail + lecturer, Vilnius/year at the bottom), in English; author "Gytis Mockevičius".
- Captions (user, 2026-12-07): every "Figure N." / "Table N." name is at most 10 words, label included. The detailed explanation is a justified body paragraph placed directly after the figure's caption or directly after the table.
- Discussion states: one seed per model; 1% line on hand-checked test ≈ 2 legit players; dil_1_32 was chosen by the CS2CD check over all 795 matches, which include the later test split; match-disjoint only; radar-based visibility (~21% teammate spotting on CS2CD); cheaters concentrate in high-rated matches.
