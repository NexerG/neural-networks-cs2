# P3 part 4: our own networks (2026-12-20)

- **Purpose:** course P3 part 4 — own network in PyTorch, full training loop, exported results, pipeline joined with parts 1-3, changes documented with their effect. Lives in `reports/p3/p3_part4.ipynb` → `p3_part4.pdf`.
- **No training (user, 2026-12-20):** "use results from what we have. no more training". Rejected plan: five CNN variants (log scaling, mean + max over time, dropout, random kill subset) x 3 seeds. Never run.

## Choices
- Code shown with `inspect.getsource` from `models/` and `train/train_mil.py` = the current version; later commits added the GRU, Transformer and context options to the loop.
- Eight networks: the seven of the final report plus the 4-min Supervised CNN on unscaled inputs (`runs/20261123-005226_cnn_mil`). It is comparable: the Supervised CNN's best epoch fell inside its first 4 minutes.
- Chosen network = highest val PR-AUC (Transformer fitted, 0.7566), not highest test.
- Part 2's baseline tables are read from the saved outputs of `p3_part2.ipynb` (BeautifulSoup, installed with nbconvert). **Re-run part 4 after part 2 changes.**
- Simple baseline on 17 channels shown next to the context-channel network, which has 8 more inputs than everything else.
- Example match = first hand-checked match in the test list (`w101`), not picked by result.
- 4.6.4 compares test PR-AUC (all) with cheaters found, 13 models with saved `test_cutoffs.jsonl`. Spearman, all 13 / our 7 networks: top 100 0.98 / 0.89, 1% line 0.61 / -0.32, 5% line 0.79 / 0.23; 11 autoencoders on all CS2CD 0.96. Its "Simple baseline" is the class-balanced one (0.636), not part 2's (0.640).

## Checks (in the notebook)
- All eight `best.pt` rescored on val and test: val PR-AUC, val loss and both test PR-AUCs equal the saved values to 4 decimals.
- Chosen network's counts at the 5% line equal `test_cutoffs.jsonl`.
- Raw `w101` → windows identical to the stored shard, scores identical to the batch scoring.
- Two executions gave identical outputs; `runs/` unchanged.

## Stated limits
- One seed per network; all scored on the same test part; `dil_1_32` picked on all CS2CD matches incl. test; score is not a probability (`pos_weight`).
