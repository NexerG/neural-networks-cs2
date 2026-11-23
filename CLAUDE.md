# CS2 Anomaly Detection — Project Briefing
**Stack:** Python 3.12, PyTorch | demoparser2 / awpy, pandas + Parquet, scikit-learn, matplotlib | cs-demo-downloader (Docker) | Git

Master's course *Artificial Neural Networks (2026)*, Practical Assignment **Option 6** (student-proposed,
approved). The proposal is `CS2_anomaly_detection_Option6_proposal.pdf` in the repo root and is the
source of truth for scope, method and deadlines.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

This is coursework I have to defend orally. A method I can't explain is worse than a weaker method I can.

## 2. Plan, Then Wait

**Analyze, write the plan, stop. Don't start until I say go.**

Every change to the repo runs four steps, in order:

1. **Analyze** - read the code that's actually involved. No plan built on a guess about what a file
   contains.
2. **Write the plan** - files touched and what changes in each, anything *new* (file, function,
   signature, dependency), what's deliberately left out, and the verification checkpoints (§5's format).
   Forks go here as forks, not as a choice already made (§1).
3. **Ask. Then stop.** The plan is the whole turn. Not a plan followed by the diff in the same breath.
4. **Go, or don't.** Approved: build exactly that. Rejected: stop and re-plan - never build a rejected
   plan in reduced form.

**Analyze against a budget.** Start at `docs/ClaudeMemory/Context/where-things-live.md` and
`docs/ClaudeMemory/Decisions/INDEX.md` - concept, then the module that owns it, then the note that
settles it. Then `grep -n` the symbol and read the window around the hit. A change confined to one
file and a handful of lines is analyzed once the index, the grep and that window agree. Changing a
data schema, a split, or a training loop's control flow, or working somewhere the indexes don't name,
widens the read to what the change touches or calls into - not to the whole file. Map the file first
(`grep -n` its `def` and `class` lines), then read those regions with `Read` and an offset. An
off-topic region stays unread. Read end to end only when the map can't say which regions matter.
"No plan built on a guess" means don't guess about the lines you're changing - it is not a licence to
read 1,200 lines to change 3.

A small change gets a small plan - one line is fine. It doesn't get to skip the gate.

Reading, searching, running a query and answering questions aren't changes. Writing to a file is.

The plan I approve is the "agreed plan" §8 protects: once you're coding, departing from it stops and
asks again.

The test: about to write to a file, and you can't point at the message where I said go? You've broken this.

## 3. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No config knobs, registries or plugin layers that weren't requested.
- No error handling for impossible scenarios.
- No framework (Lightning, Hydra, MLflow) unless I ask for it. Plain PyTorch, plain argparse/YAML.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 4. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the request.

## 5. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Parse a demo" → "Produce a per-tick table for one match with the expected columns and row count"
- "Fix the split" → "Assert no SteamID and no match ID appears in two splits, then make it pass"
- "Add the CNN" → "Train one epoch on a tiny subset without shape errors, then report PR-AUC"

For multi-step tasks, state a brief plan:

```
1. [Step]
2. [Step]
3. [Step]
4. [Step] → end: [check]
```

Checks run once per go, at the end. Not per step. A smoke check between steps is fine when the next
step depends on its output (one match extracted before the full pass over the dataset).

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant
clarification.

## 6. Comments In Code

**Rationale lives in the docs. Source files carry names, not explanations.**

- **No "why" in code.** Tradeoffs, rejected alternatives, hyperparameter reasoning, consequences -
  all of it goes to `docs/ClaudeMemory/*` and the stage reports. Never above a function.
- **Variables: comment the group, never the member.** One short label over a block of related fields.
- **Functions: one very short descriptor, or nothing.** Not a sentence about context or consequences.
  A docstring is allowed where it states shapes and units, not where it argues.
- **Inside a function: only hard loops and genuinely long functions**, to label sections. A
  straightforward ~20-line function gets nothing inside it.
- Don't re-comment code you're editing. If a comment must change, it doesn't get longer.
- **Tensor shapes are the exception worth writing:** `# (batch, window, channel)` earns its place.

```python
# WRONG - one per field, and a rationale paragraph over the function
yaw_delta = ...      # change in yaw this tick
pitch_delta = ...    # change in pitch this tick
ang_speed = ...      # angular speed

# Windows are centred on first-visibility rather than on the kill because a kill is the end of the
# behaviour we want; the approach to the target is the signal, and centring on the kill truncates it.
# We keep 3s of lead-in because reaction times above 2.5s are noise anyway.
def build_window(ticks, visibility_tick):

# RIGHT - one label for the group, one short descriptor for the function
# aim kinematics, per tick
yaw_delta = ...
pitch_delta = ...
ang_speed = ...

# Cuts one engagement window centred on first visibility. Returns (window, channel).
def build_window(ticks, visibility_tick):
```

The test: if the comment explains *why*, it belongs in ClaudeMemory, not the file.

## 7. Answering Back

**Terse plus caveats. No recap.**

- Default reply: a line or two of what changed, then genuine caveats as bullets. Nothing else.
- This governs the final reply only. During long work (extraction, training runs, multi-step edits), a
  short line on what you're doing now is wanted — silence for minutes reads as stuck.
- **Never** restate the plan, walk through code that's already in the diff, explain what the change
  "unlocks", or append next steps that weren't asked for.
- Caveats are only things that bite: assumptions made, signatures changed, scope left out, things
  that will now break. No caveats means no caveats section - don't invent one.
- **Method discussion is terse by default too.** Full reasoning when asked "why", when asked for
  options, or in plan mode. Don't volunteer the deep dive.
- **Metrics go in a table, never in prose or bullets.** One row per run; the run id as a column; the
  baseline as its own row when there is one; a range across seeds when runs spread, not the best seed.
- When showing code in a reply, show only what changes and where it goes, not the whole file. A new
  function or class is written out in full, without imports unless they come from a new dependency.

## 8. Mid-Implementation Changes

**Any departure from the agreed plan stops and asks. No exceptions.**

- If implementing reveals the plan doesn't work, stop. State what broke, give the options, wait.
- This includes small departures: a different feature channel, an extra hyperparameter, a changed
  return shape, a new file, renaming something already named, an edge case handled a way not discussed.
- Never "just make it work" and report it afterwards. A round-trip is cheaper than drift I don't notice.
- Do finish every part that doesn't depend on the answer before asking, so the round-trip costs one
  message and not the whole task.

## 9. Git Commits

**Subject plus one-line bullets. Nothing else.**

- Imperative subject, sentence case, no period, ~50-70 chars, no `feat:`/`fix:` prefix.
- Blank line, then one-line bullets of *what changed* - as many as the commit needs, each fitting a
  single unwrapped line. A small commit is subject-only.
- No opening prose paragraph, no `Key changes:` header, no closing paragraph, no metrics or
  verification block.
- Bullets say what changed, not why. Rejected alternatives and measurements go to
  `docs/ClaudeMemory/Decisions/*`, same as §6.
- **Never** add a `Co-Authored-By` trailer.
- **Commit as me, never as Claude.** Author and committer are
  `NexerG <68482683+NexerG@users.noreply.github.com>`; check `git config user.name` before committing.
- **Never commit unless I ask.** Finishing a change is not asking.
- **One commit unless I ask for more.** Everything in the tree lands as a single commit, however many
  concerns it spans. Split into slices only when I explicitly ask for multiple commits.
- **Nothing is left behind.** Anything uncommitted in the tree goes into the next commit, including
  changes that predate the session or were made by someone else. Never commit a subset of paths and
  leave the rest dirty.
- **Never commit** secrets, `.dem` files, Parquet shards, checkpoints or run logs. See §13.

```
Cut engagement windows at ingest instead of storing per-tick tables

- Parser emits windows keyed by (match, steamid, engagement) straight to Parquet
- Raw per-tick frame is dropped after windowing, so one match stays under 20 MB
- Visibility tick comes from the parser's event stream, not a recomputed trace
- Window length and lead-in are config, defaulted to 192 ticks / 3 s
```

## 10. Cheaper Agents For Easier Work

**Hand off the mechanical. Keep the judgment. Verify everything that comes back.**

**The plan names the handoff.** §2's plan says which parts go to a cheaper subagent and which you keep;
approving the plan is the permission to spawn, so don't ask again at the point of spawning. Work that
never reached a plan - a mechanical sweep discovered mid-task - still goes out under standing
permission, no need to ask me each time.

- **Goes out:** work where the decision is already made and only the typing is left. Applying an agreed
  pattern across N call sites, mass renames, gathering "which files mention X", reading a file set to
  answer one specific question, transcribing a table, summarising a library's API surface.
- **Stays with you:** everything in §1 and §2 - method, forks, the plan itself. Feature definitions,
  split construction, loss choice, evaluation protocol, anything that touches leakage or label
  semantics. Anything that could turn into a departure (§8), because a subagent cannot notice it is
  departing from a plan it was never shown.
- **The brief must stand alone.** Paths, exact old and new text, and the boundary of what it may touch.
  If you find yourself writing "use your judgment", it does not qualify.
- **Their report is not evidence.** Read the diff, run it, and answer for it as if you wrote it. Never
  repeat a subagent's claim to me as a verified result.
- Splitting is for saving cost on bulk, not for skipping the thinking. One agent per mechanical
  sweep, not one per file.

The test: could you write the instruction precisely enough that a wrong result would be obvious on
sight? Then send it. Otherwise do it yourself.

## 11. Editing Files

**Edit files with the editing tools. Never through a shell script.**

- A file in the repo changes through Read / Edit / Write. Not `sed -i`, not a perl one-liner, not a
  heredoc that rewrites a file, not a script that patches text.
- Shell keeps what it is for: running training, `git`, searching, inspecting data. `cat` or `grep` to
  *look* at a file is fine; redirecting onto a tracked file is not.
- Scratch files outside the repo are not files we are editing - a temp script there is still shell's.
- The reason is not the result. A scripted edit is invisible in the tool log and half-applies when one
  pattern misses.

The test: is a tracked file about to change? Then an edit tool is what changes it.

## 12. Numbers Are Not Prose

**Every number I can quote in a report traces to a run that actually happened.**

- **Never invent, estimate or "illustrate" a metric.** No placeholder PR-AUC, no plausible-looking
  table, no "typically around 0.7". If a run hasn't happened, say so.
- A reported number names the run: config, seed, split, commit. Results land in `runs/<id>/` with the
  resolved config and metrics next to them; the report reads from there.
- **Fixed seed, pinned environment.** Seed everything (`random`, `numpy`, `torch`, CUDA) and record it.
  Nondeterminism that can't be removed gets stated, not hidden.
- If a result looks too good, treat it as leakage until proven otherwise (§14) and say so before I ask.

## 13. Data, Secrets And What Never Enters Git

- **Secrets by environment injection only.** Steam API key, bot-account credentials and match-history
  auth codes live in `.env` / environment variables that are gitignored. Never in a committed config,
  never in a notebook cell, never echoed into a log or a chat message.
- **SteamID64 is pseudonymous personal data.** It is hashed (salted, salt not committed) the moment it
  enters the stored dataset. No raw SteamID in Parquet, in figures, in logs or in the report. No player
  is named anywhere.
- **Not in Git:** `.dem` files, decompressed demos, Parquet shards, checkpoints, `runs/`, `.env`,
  downloader bookkeeping volumes.
- **Formats:** tabular data is **Parquet**, config is **YAML**, metrics are **JSON Lines**. No pickles
  for anything that must survive a refactor; no CSV for tick-scale data.
- Raw demos are discarded after windowing (proposal §6) - deleting one is expected, but confirm before
  deleting anything under the demo directory, since re-download may no longer be possible.

## 14. Leakage Is The Failure Mode

Splits are **disjoint by player and by match**. Not "shuffled with a fixed seed" - disjoint.

- A window, a bag and a player-match never straddle train/val/test.
- Standardisation statistics are fit on **train only**, then applied.
- Aggregate baselines use the same split object as the sequence models, so the comparison is honest.
- The split is built once, written to disk, and committed as a manifest of IDs - not recomputed per run.
- Any change to split construction is an architectural change: §2 plan, no exceptions.

**Do not** propose a random `train_test_split` over windows. It is the single mistake this project is
most likely to make and the one an examiner will look for first.

## Repository Structure

**Nothing below exists yet** apart from the proposal PDF and this file - it is the intended layout, to
be created when the step that needs it is approved. Don't assume a path is there; list it first.

| Path | Purpose |
|------|---------|
| `acquisition/` | cs-demo-downloader config, compose file, ban-label polling against the Steam Web API |
| `ingest/` | Demo → per-tick table → engagement windows → Parquet. Parser wrappers live here |
| `features/` | Channel computation: aim kinematics, target-relative geometry, visibility timing, firing, movement |
| `data/` | Dataset and bag classes, split construction, the committed split manifest |
| `models/` | Baselines (sklearn), temporal CNN, GRU/LSTM, Transformer encoder, autoencoder, attention pooling |
| `train/` | Training loops, losses (class-weighted / focal), checkpointing |
| `eval/` | PR-AUC, precision@k, recall at fixed FPR, calibration, ablations, figures |
| `configs/` | YAML run configs, one per experiment |
| `runs/` | Run outputs - gitignored |
| `reports/` | Stage 1/2/3 deliverables and their figures |
| `docs/ClaudeMemory/` | Claude's working memory (below) |

## Memory

Claude keeps repo-committed working memory under **`docs/ClaudeMemory/`** - terse, machine-readable
bullets and tables, version-controlled, distinct from the human-facing prose in `reports/`.

- `ClaudeMemory/Context/` — where things live, dataset schema, column meanings, orientation.
- `ClaudeMemory/Patterns/` — recurring "how to do X here" recipes (parse a demo, add a channel, add a run).
- `ClaudeMemory/Decisions/` — why the method is what it is: window length, pooling choice, loss choice,
  rejected alternatives. This is what the oral defence is built from.
- `ClaudeMemory/Mistakes/` — past errors, so they are not repeated. Leakage incidents go here first.

**Workflow before suggesting code:** read `CLAUDE.md` → check `docs/ClaudeMemory/Context/` → check
`docs/ClaudeMemory/Decisions/`. When creating new logic or a new experiment family, update them.

## Shared Conventions

- **Style:** plain functions and small dataclasses. Classes only where state genuinely persists
  (datasets, models, trainers). No inheritance hierarchies for feature code.
- **Naming:** `snake_case` functions and variables, `PascalCase` classes, `UPPER_SNAKE` constants.
- **Type hints on public functions**, especially anything returning a tensor or a DataFrame.
- **Shapes are documented, not inferred:** `(batch, window, channel)` stated where it enters and leaves.
- **Notebooks are for looking, not for source.** Anything that produces a reported number lives in a
  module and is called from a script. No `.ipynb` in the import path.
- **No new dependency without flagging it first**, and it lands pinned in the environment file.
- Paths come from a config, never hardcoded absolutes.

## Method — Key Facts

From the approved proposal. Don't quietly redesign any of this; changes go through §2.

- **Unit of label:** the *player-match*. Unit of model input: a fixed-length **engagement window**,
  `(window, channel)`. A player-match is a **bag** of windows → **multiple-instance learning** with
  **attention-weighted pooling**, and the attention map is the project's main interpretability output.
- **Windows are centred on informative moments** - primarily from shortly before an enemy becomes
  visible until the exchange resolves. Channels: aim kinematics (yaw/pitch deltas, angular speed,
  acceleration, jerk); target-relative geometry (crosshair-to-hitbox angle, its rate, overshoot);
  visibility-conditioned timing (reaction time, **and correction toward not-yet-visible enemies**);
  firing behaviour (time-to-trigger, shot intervals, recoil error); movement context.
- **Labels are weak, delayed and incomplete.** Positive = a ban issued *after* the match was played,
  derived from `ISteamUser/GetPlayerBans` (`DaysSinceLastBan`). Unbanned ≠ clean: this is
  **positive-and-unlabelled** learning, so measured precision is a *pessimistic bound*. Never write it
  up as if the labels were clean.
- **Imbalance ~1-5% positives.** Accuracy is meaningless here. Report **PR-AUC**, **precision@k**,
  **recall at fixed low FPR**; ROC-AUC secondary only. Class-weighted or focal loss over naive
  resampling, with the effect of each measured.
- **Model ladder, in order:** non-neural baselines on aggregate features (logistic regression, GBM) →
  **dilated 1D temporal CNN (the primary model)** → GRU/LSTM → small Transformer encoder. A neural
  model that doesn't beat the baselines has to justify itself.
- **Unsupervised track runs in parallel:** an autoencoder trained on never-banned players only;
  reconstruction error as an anomaly score. This is the fallback if positives are too scarce, and the
  scientific question survives the pivot.
- **The confounder to beat is "good player", not "cheater".** Evaluate on high-rank unbanned players
  and ablate the raw accuracy-related channels. Report skill bracket and map per split.

## Stage Plan

| Stage | Deadline | Deliverable |
|-------|----------|-------------|
| 1 | **28 September 2026** | Expanded plan, pipeline diagram, one fully parsed match, feature set and model family described, fallback plan stated. Collection pipeline running end to end at small scale. |
| 2 | **9 November 2026** | Full dataset collected and versioned, features finalised, dataset statistics, baselines plus first 1D CNN, evaluation protocol fixed (player- and match-disjoint), error analysis. |
| 3 | **14 December 2026** | Full model comparison, feature-group ablation, calibration, interpretability, critical discussion of false positives on high-skill players and label noise. Final report, reproducible code, oral defence. |

**Current focus: Stage 1.** Acquisition runs *continuously from now* - demos expire, and collection
being late is the one risk that cannot be recovered later in the semester.

## Ethics And Scope — Non-Negotiable

- This is a **detection-side** study. No cheating software is obtained, executed, described or
  reverse-engineered, and nothing here probes or evades an anti-cheat system. If a request drifts that
  way, stop and say so.
- Model output is a **ranking aid for human review**, never an automated ban mechanism, and the report
  quantifies the false-positive cost of treating it otherwise. No output is published as an accusation
  against an identifiable account.

## What Claude Should NOT Do

- Don't propose a random split over windows, or any split not disjoint by player *and* match (§14).
- Don't report, estimate or illustrate a metric that no run produced (§12).
- Don't put a SteamID, API key or auth code anywhere that could be committed or logged (§13).
- Don't add a training framework, experiment tracker or config system I didn't ask for (§3).
- Don't redesign the feature set, pooling or evaluation protocol without a §2 plan - the proposal is
  approved coursework, not a draft.
- Don't fold the unsupervised autoencoder track into the supervised one; it is the fallback and stays
  independently runnable.
- Don't touch anything on the cheating side of the problem (see Ethics).
