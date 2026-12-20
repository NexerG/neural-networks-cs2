import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

from eval.cs2cd_check import load_shards
from eval.summarise_run import val_errors
from features.channels import CHANNELS, CONTEXT_CHANNELS

RUNS = Path("runs")
OUT = Path("reports/final/figures")
EXTRACT_CONFIG = Path("configs/extract.yaml")
W = 6.3

# palette
TEXT, TEXT2, GRID, EDGE, FILL = "#191919", "#666666", "#e6e6e6", "#bdbdbd", "#f5f5f5"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
RED, PURPLE = "#d62828", "#7b2cbf"
FAMILY_COLOR = {"CNN": BLUE, "GRU": ORANGE, "Transformer": AQUA}
RAMP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

# runs
CNN_AE = {"base": "20261120-174513_base", "width32": "20261120-194845_width32",
          "width128": "20261121-134031_width128", "latent8": "20261121-154536_latent8",
          "latent32": "20261121-192648_latent32", "dil_1_2": "20261121-215530_dil_1_2",
          "dil_1_32": "20261122-095255_dil_1_32", "lr3e-4": "20261122-121755_lr3e-4"}
AE = {**CNN_AE, "GRU autoencoder": "20261201-141521_gru_base",
      "Transformer autoencoder": "20261202-141830_tf_base",
      "Transformer autoencoder, context channels": "20261206-161033_tf_ctx"}
RAW_AE = {"dil_1_32": "20261123-003102_dil_1_32", "width32": "20261123-003513_width32",
          "base": "20261123-003922_base", "latent32": "20261123-004334_latent32"}
SUP = {"Supervised CNN": "20261122-210637_cnn_mil", "dil_1_32 fitted": "20261125-163200_cnn_mil_ae_init",
       "Supervised GRU": "20261201-162513_gru_mil", "GRU fitted": "20261201-165725_gru_mil_ae_init",
       "Supervised Transformer": "20261201-184735_tf_mil", "Transformer fitted": "20261202-162647_tf_mil_ae_init",
       "Transformer fitted, context channels": "20261206-203901_tf_mil_ctx_ae_init"}
CTX_RUN = SUP["Transformer fitted, context channels"]

# (label, run holding the scores, score key, group, family)
SCORED = [
    ("Simple baseline", SUP["Supervised CNN"], "logreg", "Baseline", None),
    ("Simple baseline, 17 channels", CTX_RUN, "logreg", "Baseline", None),
    ("dil_1_32", SUP["Supervised CNN"], "ae", "Autoencoder", "CNN"),
    ("GRU autoencoder", SUP["Supervised GRU"], "ae", "Autoencoder", "GRU"),
    ("Transformer autoencoder", SUP["Supervised Transformer"], "ae", "Autoencoder", "Transformer"),
    ("Transformer autoencoder, context channels", CTX_RUN, "ae", "Autoencoder", "Transformer"),
    ("Supervised CNN", SUP["Supervised CNN"], "cnn_mil", "Supervised", "CNN"),
    ("Supervised GRU", SUP["Supervised GRU"], "gru_mil", "Supervised", "GRU"),
    ("Supervised Transformer", SUP["Supervised Transformer"], "tf_mil", "Supervised", "Transformer"),
    ("dil_1_32 fitted", SUP["dil_1_32 fitted"], "cnn_mil", "Fitted", "CNN"),
    ("GRU fitted", SUP["GRU fitted"], "gru_mil", "Fitted", "GRU"),
    ("Transformer fitted", SUP["Transformer fitted"], "tf_mil", "Fitted", "Transformer"),
    ("Transformer fitted, context channels", CTX_RUN, "tf_mil", "Fitted", "Transformer"),
]
EVAL_KEY = {"ae": {SUP["Supervised CNN"]: "ae_dil_1_32", SUP["Supervised GRU"]: "ae_gru_base",
                   SUP["Supervised Transformer"]: "ae_tf_base", CTX_RUN: "ae_tf_ctx"}}


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Calibri", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.edgecolor": EDGE, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.3, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def plain_log(axis) -> None:
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cfg(run: str) -> dict:
    return yaml.safe_load((RUNS / run / "config.yaml").read_text())


# Epochs, best epoch and timing of one run from metrics.jsonl and train.log.
def run_stats(run: str, supervised: bool) -> dict:
    m = jsonl(RUNS / run / "metrics.jsonl")
    best = max(m, key=lambda r: r["val_pr_auc"]) if supervised else min(m, key=lambda r: r["val_loss"])
    log = (RUNS / run / "train.log").read_text(encoding="utf-8")
    speed = [int(s.replace(",", "")) for s in re.findall(r"([\d,]+) (?:win|bags)/s", log)]
    return {"run": run, "epochs": m[-1]["epoch"], "best_epoch": best["epoch"],
            "best": best["val_pr_auc"] if supervised else best["val_loss"],
            "min_to_best": best["elapsed_s"] / 60, "total_min": m[-1]["elapsed_s"] / 60,
            "params": int(re.search(r"model: ([\d,]+) parameters", log).group(1).replace(",", "")),
            "speed_median": float(np.median(speed)), "speed_unit": "bags/s" if supervised else "windows/s",
            "gpu_peak_gb": max(float(g) for g in re.findall(r"gpu ([\d.]+) GB", log)),
            "gpu": re.search(r"'gpu': '([^']+)'", log).group(1)}


def bars_with_labels(ax, y, values, labels, color, height=0.6, **kw) -> None:
    ax.barh(y, values, height=height, color=color, edgecolor="white", linewidth=0.8, **kw)
    span = ax.get_xlim()[1] if ax.get_xlim()[1] > 1 else max(values)
    for yi, v, lab in zip(y, values, labels):
        ax.text(v + 0.01 * span, yi, lab, va="center", ha="left", fontsize=7.5, color=TEXT)


# ---------------------------------------------------------------- data
def dataset_counts() -> dict:
    out_dir = Path(yaml.safe_load(EXTRACT_CONFIG.read_text())["out_dir"])
    done = re.search(r"(\d+) matches processed, (\d+) windows.*?(\d+) ineligible",
                     (out_dir / "extract.log").read_text(encoding="utf-8").splitlines()[-1])
    man = json.loads(Path("data/split_manifest.json").read_text())
    folders, ineligible = int(done.group(1)), int(done.group(3))
    csds = {"folders": folders, "eligible_folders": folders - ineligible,
            "duplicates_dropped": len(man["duplicates_dropped"]),
            "distinct_eligible": folders - ineligible - len(man["duplicates_dropped"]),
            "with_windows": sum(len(v) for v in man["splits"].values()), "splits": {}}
    for s, ms in man["splits"].items():
        csds["splits"][s] = {"matches": len(ms), "windows": sum(
            pq.ParquetFile(Path(man["windows_dir"]) / f"{m}.parquet").metadata.num_rows for m in ms)}
    cman = json.loads(Path("data/cs2cd_split_manifest.json").read_text())
    cs2cd = {"splits": {}}
    for s, ms in cman["splits"].items():
        df = pd.concat([pq.read_table(Path(cman["windows_dir"]) / f"{m}.parquet",
                                      columns=["match_id", "attacker", "cheater"]).to_pandas() for m in ms])
        bags = df.groupby(["match_id", "attacker"])["cheater"].max()
        cs2cd["splits"][s] = {"matches": len(ms), "reviewed_matches": sum(m.startswith("w") for m in ms),
                              "windows": len(df), "bags": len(bags), "cheaters": int(bags.sum())}
    return {"csds": csds, "cs2cd": cs2cd}


def fig_datasets(n: dict) -> None:
    c, d = n["csds"], n["cs2cd"]
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.9), gridspec_kw={"width_ratios": [1.1, 1, 1], "wspace": 0.4})
    ax = axes[0]
    stages = [("Match folders", c["folders"]), ("10 players, 64 tick", c["eligible_folders"]),
              ("Duplicates removed", c["distinct_eligible"]), ("With kill windows", c["with_windows"])]
    ax.set_xlim(0, 1700)
    bars_with_labels(ax, range(4), [v for _, v in stages], [f"{v:,}" for _, v in stages], BLUE)
    ax.set_yticks(range(4), [s for s, _ in stages]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_title("CSDS matches"); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax = axes[1]
    sp = ["train", "val", "test"]
    ax.set_xlim(0, 240000)
    bars_with_labels(ax, range(3), [c["splits"][s]["windows"] for s in sp],
                     [f"{c['splits'][s]['windows']:,} · {c['splits'][s]['matches']} matches" for s in sp], BLUE)
    ax.set_yticks(range(3), sp); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_title("CSDS windows"); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax = axes[2]
    legit = [d["splits"][s]["bags"] - d["splits"][s]["cheaters"] for s in sp]
    cheat = [d["splits"][s]["cheaters"] for s in sp]
    ax.set_xlim(0, 13000)
    ax.barh(range(3), legit, height=0.6, color=BLUE, edgecolor="white", linewidth=0.8, label="legit")
    ax.barh(range(3), cheat, left=legit, height=0.6, color=ORANGE, edgecolor="white", linewidth=0.8,
            label="cheaters")
    for i, s in enumerate(sp):
        ax.text(d["splits"][s]["bags"] + 130, i, f"{d['splits'][s]['bags']:,} · {cheat[i]} cheaters", va="center",
                fontsize=7.5)
    ax.set_yticks(range(3), sp); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_title("CS2CD player-matches"); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, handlelength=1)
    save(fig, "datasets")


def fig_window() -> dict:
    c = cfg(AE["Transformer autoencoder, context channels"])["paths"]
    man = json.loads(Path(c["manifest"]).read_text())
    n_ch = len(CHANNELS) + len(CONTEXT_CHANNELS)
    view = len(CHANNELS) + CONTEXT_CHANNELS.index("vic_in_view")
    x = meta = None
    for m in man["splits"]["val"]:
        t = pq.read_table(Path(c["windows_dir"]) / f"{m}.parquet")
        xs = t.column("x").combine_chunks().flatten().to_numpy().reshape(t.num_rows, 384, n_ch)
        hit = np.where((xs[:, 0, view] == 0) & (xs[:, :, view].max(axis=1) == 1))[0]
        if len(hit):
            x, meta = xs[hit[0]], t.slice(int(hit[0]), 1).drop(["x"]).to_pylist()[0]
            break
    t = (np.arange(384) - 320) / 64
    fig, axes = plt.subplots(9, 2, figsize=(W, 5.0), sharex=True, gridspec_kw={"hspace": 0.35, "wspace": 0.42})
    names = [CHANNELS, CONTEXT_CHANNELS]
    for col in range(2):
        for row in range(9):
            ax = axes[row, col]
            if row >= len(names[col]):
                ax.axis("off")
                continue
            i = row if col == 0 else len(CHANNELS) + row
            ax.axvline(0, color=GRAY, lw=0.8)
            ax.plot(t, x[:, i], color=BLUE, lw=0.9)
            ax.set_ylabel(names[col][row], rotation=0, ha="right", va="center", fontsize=7.5)
            if set(np.unique(x[:, i])) <= {0.0, 1.0}:
                ax.set_ylim(-0.15, 1.15)
                ax.set_yticks([0, 1])
            else:
                ax.yaxis.set_major_locator(plt.MaxNLocator(2))
            ax.tick_params(labelsize=6.5)
            ax.grid(axis="x", visible=False)
    axes[0, 0].set_title("Aim and movement (9 channels)")
    axes[0, 1].set_title("Context (8 channels)")
    axes[8, 0].set_xlabel("seconds from the kill")
    axes[7, 1].set_xlabel("seconds from the kill")
    axes[7, 1].xaxis.set_tick_params(labelbottom=True)
    save(fig, "window")
    return {"match_id": meta["match_id"], "map": meta["map"], "weapon": meta["weapon"]}


def fig_around_kill() -> dict:
    c = cfg(SUP["Supervised CNN"])["paths"]
    ms = json.loads(Path(c["manifest"]).read_text())["splits"]["train"]
    x, meta = load_shards([Path(c["windows_dir"]) / f"{m}.parquet" for m in ms], ["cheater"])
    y = meta["cheater"].to_numpy().astype(bool)
    t = (np.arange(384) - 320) / 64
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"wspace": 0.3})
    i_speed, i_err = CHANNELS.index("ang_speed"), CHANNELS.index("xhair_err")
    out = {"windows_legit": int((~y).sum()), "windows_cheaters": int(y.sum())}
    for lab, sel, color in (("legit", ~y, BLUE), ("cheaters", y, ORANGE)):
        speed, err = x[sel, :, i_speed].mean(axis=0), np.median(x[sel, :, i_err], axis=0)
        axes[0].plot(t, speed, color=color, label=lab)
        axes[1].plot(t, err, color=color, label=lab)
        out[lab] = {"xhair_median_at_-5s": float(err[0]), "xhair_median_at_kill": float(err[320]),
                    "speed_mean_-5s_to_-1s": float(speed[:256].mean())}
    for ax in axes:
        ax.axvline(0, color=GRAY, lw=0.8)
        ax.set_xlabel("seconds from the kill")
    axes[0].set_title("Mean aim speed (deg/tick)")
    axes[1].set_title("Median crosshair-to-victim angle (deg)")
    axes[0].legend(loc="upper left")
    save(fig, "around_kill")
    return out


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, title, body, fc=FILL, ec=EDGE) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8, weight="bold")
    ax.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=7.2, color=TEXT, linespacing=1.3)


def arrow(ax, a, b, dashed=False, label=None, label_xy=None) -> None:
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=0.9, shrinkA=0, shrinkB=0,
                                                    linestyle=(0, (3, 2)) if dashed else "-"))
    if label:
        ax.text(*label_xy, label, fontsize=7, color=TEXT2, ha="center", va="center", style="italic")


def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(W, 2.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    box(ax, 0, 27, 17, 17, "CSDS", "1,041 CS2 matches\nDecember 2023\nno cheater labels")
    box(ax, 0, 2, 17, 17, "CS2CD", "795 CS2 matches\ncheaters listed\nper player")
    box(ax, 22, 27, 21, 17, "Kill windows", "killer's view\n5 s before + 1 s after\n384 ticks × 9 (or 17)")
    box(ax, 22, 2, 21, 17, "Kill windows → bags", "same windows, one bag\nper player per match\n384 ticks × 9 (or 17)")
    box(ax, 48, 27, 22, 17, "Autoencoders", "CNN · GRU · Transformer\nrebuild normal windows\nscore = rebuild error")
    box(ax, 48, 2, 22, 17, "Supervised, fitted", "CNN · GRU · Transformer\nattention over a bag\nscore = model output")
    box(ax, 76, 13, 24, 20, "CS2CD test split", "119 matches, 1,089 players\nlines fixed on val:\ncheaters caught,\nlegit wrongly accused",
        fc="#eaf2fc", ec=BLUE)
    arrow(ax, (17, 35.5), (22, 35.5)); arrow(ax, (43, 35.5), (48, 35.5))
    arrow(ax, (17, 10.5), (22, 10.5)); arrow(ax, (43, 10.5), (48, 10.5))
    arrow(ax, (70, 35.5), (76, 28)); arrow(ax, (70, 10.5), (76, 18))
    arrow(ax, (59, 27), (59, 19), dashed=True, label="encoder copied\n(fitted models)", label_xy=(66.5, 23))
    save(fig, "pipeline")


def fig_models() -> None:
    fig, ax = plt.subplots(figsize=(W, 4.0))
    ax.set_xlim(0, 100); ax.set_ylim(-2, 66); ax.axis("off")
    cols = [(0, "(a) Autoencoder", [("Kill window", "384 ticks × 9 channels"),
                                    ("Encoder", "CNN, GRU or Transformer"),
                                    ("Code", "48 × 16 = 768 numbers"),
                                    ("Decoder", "mirror of the encoder"),
                                    ("Rebuilt window", "score = squared difference,\naveraged over the player's windows")]),
            (34.5, "(b) Supervised model", [("Bag", "all kill windows of one\nplayer in one match"),
                                            ("Encoder", "the same for every window"),
                                            ("Attention", "one weight per window,\nweights sum to 1"),
                                            ("Weighted sum", "one vector per player-match"),
                                            ("Output", "one cheater score")]),
            (69, "(c) Fitted model", [("Autoencoder", "trained on CSDS, no labels"),
                                      ("Copy encoder", "trained weights become\nthe starting encoder of (b)"),
                                      ("Supervised model", "as (b)"),
                                      ("Training", "on CS2CD labels,\nall layers keep learning"),
                                      ("Output", "one cheater score")])]
    for x0, title, steps in cols:
        ax.text(x0, 65, title, fontsize=9, weight="bold", va="top")
        for k, (name, body) in enumerate(steps):
            y = 50 - k * 12.6
            fc, ec = (("#eaf2fc", BLUE) if name in ("Code", "Attention", "Copy encoder") else (FILL, EDGE))
            ax.add_patch(FancyBboxPatch((x0, y), 31, 10.4, boxstyle="round,pad=0,rounding_size=1.0",
                                        fc=fc, ec=ec, lw=0.8))
            ax.text(x0 + 15.5, y + 8.2, name, fontsize=7.8, weight="bold", ha="center", va="center")
            ax.text(x0 + 15.5, y + 3.9, body, fontsize=6.8, ha="center", va="center", linespacing=1.15)
            if k:
                ax.annotate("", xy=(x0 + 15.5, y + 10.4), xytext=(x0 + 15.5, y + 12.6),
                            arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=0.8, shrinkA=0, shrinkB=0))
    save(fig, "models")


# ---------------------------------------------------------------- training
def fig_test1() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(W, 3.0), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.45, "wspace": 0.12})
    for ax, (name, run) in zip(axes.flat, CNN_AE.items()):
        m = jsonl(RUNS / run / "metrics.jsonl")
        t, v = np.array([r["elapsed_s"] for r in m]) / 60, np.array([r["val_loss"] for r in m])
        ax.plot(t, v, color=BLUE, lw=0.7)
        b = int(v.argmin())
        ax.plot(t[b], v[b], "o", ms=4, color=ORANGE, mec="white", mew=0.8)
        ax.set_yscale("log"); ax.set_ylim(4e-4, 1); plain_log(ax.yaxis)
        ax.set_title(name, fontsize=8.5)
        ax.text(0.97, 0.93, f"best {v[b]:.5f}", transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_xticks([0, 60, 120])
    for ax in axes[1]:
        ax.set_xlabel("minutes")
    for ax in axes[:, 0]:
        ax.set_ylabel("val MSE")
    save(fig, "test1_curves")


def per_channel_errors() -> dict:
    out = {}
    for name, run in {**AE, **{f"raw {k}": v for k, v in RAW_AE.items()}}.items():
        err, _ = val_errors(RUNS / run, cfg(run))
        out[name] = err.mean(axis=0).tolist()
    return out


def fig_channel_error(pce: dict) -> None:
    names = list(AE)
    z = np.array([pce[k] for k in names])
    fig, ax = plt.subplots(figsize=(W, 3.1))
    im = ax.imshow(z, cmap=RAMP, norm=LogNorm(vmin=z.min(), vmax=z.max()), aspect="auto")
    ax.set_xticks(range(len(CHANNELS)), CHANNELS, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("val MSE of the channel (log scale)")
    plain_log(cb.ax.yaxis)
    cb.outline.set_visible(False)
    save(fig, "channel_error")


def fig_raw(pce: dict) -> dict:
    std = np.array(json.loads((RUNS / CNN_AE["base"] / "norm_stats.json").read_text())["std"])
    share = np.array([np.array(pce[f"raw {k}"]) / std ** 2 for k in RAW_AE])
    mean, lo, hi = share.mean(axis=0), share.min(axis=0), share.max(axis=0)
    fig, ax = plt.subplots(figsize=(W, 2.2))
    xs = np.arange(len(CHANNELS))
    ax.bar(xs, mean, width=0.55, color=BLUE)
    ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2)
    ax.axhline(1, color=TEXT2, lw=0.8)
    ax.text(-0.4, 1.3, "1.0 = no better than always guessing the channel's average", ha="left",
            va="center", fontsize=7, color=TEXT2)
    ax.set_xticks(xs, CHANNELS, rotation=35, ha="right")
    ax.set_ylabel("share of variation left")
    ax.set_ylim(0, 1.4)
    ax.grid(axis="x", visible=False)
    save(fig, "raw_inputs")
    return {"channels": CHANNELS, "mean": mean.tolist(), "min": lo.tolist(), "max": hi.tolist()}


def fig_supervised_curves() -> None:
    fam = {"CNN": ["Supervised CNN", "dil_1_32 fitted"], "GRU": ["Supervised GRU", "GRU fitted"],
           "Transformer": ["Supervised Transformer", "Transformer fitted", "Transformer fitted, context channels"]}
    colors = [BLUE, ORANGE, AQUA]
    kinds = ["supervised, random start", "fitted (encoder from the autoencoder)", "fitted, context channels"]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.5), sharex=True, gridspec_kw={"hspace": 0.3, "wspace": 0.28})
    for j, (f, names) in enumerate(fam.items()):
        for k, name in enumerate(names):
            m = jsonl(RUNS / SUP[name] / "metrics.jsonl")
            t = np.array([r["elapsed_s"] for r in m]) / 60
            pr, tl = np.array([r["val_pr_auc"] for r in m]), np.array([r["train_loss"] for r in m])
            keep = t <= 50
            b = int(pr.argmax())
            axes[0, j].plot(t[keep], pr[keep], color=colors[k], lw=0.9, label=kinds[k])
            axes[0, j].plot(t[b], pr[b], "o", ms=4, color=colors[k], mec="white", mew=0.8)
            axes[1, j].plot(t[keep], tl[keep], color=colors[k], lw=0.9)
        axes[0, j].set_title(f)
        axes[1, j].set_yscale("log")
        plain_log(axes[1, j].yaxis)
        axes[1, j].set_xlabel("minutes")
        axes[0, j].set_ylim(0.4, 0.8)
    axes[0, 0].set_ylabel("val PR-AUC")
    axes[1, 0].set_ylabel("train loss")
    handles = [plt.Line2D([], [], color=c, lw=1.3) for c in colors]
    fig.legend(handles, kinds, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    save(fig, "supervised_curves")


# ---------------------------------------------------------------- results
def ae_check() -> dict:
    out = {}
    for name, run in AE.items():
        d = jsonl(RUNS / run / "cs2cd_check.jsonl")[0]
        a, r = d["groups"]["all"], d["groups"]["reviewed"]
        out[name] = {"run": run, "best_val_mse": min(x["val_loss"] for x in jsonl(RUNS / run / "metrics.jsonl")),
                     "cheaters": a["n_cheaters"], "legit_all": a["n_player_matches"] - a["n_cheaters"],
                     "legit_reviewed": r["n_player_matches"] - r["n_cheaters"],
                     "flag_cheaters": round(a["flag_rate_cheaters"] * a["n_cheaters"]),
                     "flag_legit_all": round(a["flag_rate_legit"] * (a["n_player_matches"] - a["n_cheaters"])),
                     "flag_legit_reviewed": round(r["flag_rate_legit"] * (r["n_player_matches"] - r["n_cheaters"])),
                     "pr_auc_reviewed": r["metrics"]["pr_auc"], "pr_auc_all": a["metrics"]["pr_auc"],
                     "roc_auc_reviewed": r["metrics"]["roc_auc"], "roc_auc_all": a["metrics"]["roc_auc"],
                     "chance_reviewed": r["chance"]["pr_auc"], "chance_all": a["chance"]["pr_auc"]}
    return out


LABEL_OFFSET = {"base": (6, 0), "width32": (6, 0), "width128": (5, -7), "latent8": (-6, 0),
                "latent32": (6, 0), "dil_1_2": (-6, 0), "dil_1_32": (6, 0), "lr3e-4": None,
                "GRU autoencoder": (6, 0), "Transformer autoencoder": (-6, 0),
                "Transformer autoencoder, context channels": (-6, 0)}


def fig_rebuild_vs_flags(chk: dict) -> None:
    fig, ax = plt.subplots(figsize=(W, 2.8))
    fam = lambda n: "GRU" if "GRU" in n else "Transformer" if "Transformer" in n else "CNN"
    for n, d in chk.items():
        ax.plot(d["best_val_mse"], d["flag_cheaters"], "o", ms=5, color=FAMILY_COLOR[fam(n)], mec="white", mew=0.8)
        if LABEL_OFFSET[n]:
            dx, dy = LABEL_OFFSET[n]
            text = "dil_1_2, lr3e-4" if n == "dil_1_2" else n
            ax.annotate(text, (d["best_val_mse"], d["flag_cheaters"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7, ha="left" if dx > 0 else "right", va="center", color=TEXT)
    ax.set_xscale("log")
    plain_log(ax.xaxis)
    ax.set_xlabel("best val MSE on CSDS (log scale; lower = rebuilds normal windows better)")
    ax.set_ylabel("cheaters flagged")
    ax.set_title(f"Cheaters flagged at the CSDS 1% line (of {chk['base']['cheaters']:,})")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=5) for c in FAMILY_COLOR.values()]
    ax.legend(handles, list(FAMILY_COLOR), loc="upper right")
    save(fig, "rebuild_vs_flags")


def cutoff_counts() -> dict:
    out = {}
    for label, run, key, group, family in SCORED:
        rules = jsonl(RUNS / run / "test_cutoffs.jsonl")[0]["rules"]
        out[label] = {"group": group, "family": family, "run": run}
        for rule in ("1% false alarms", "5% false alarms"):
            r = rules[rule][key]
            out[label][rule[:2]] = {"caught": r["all"]["cheaters_yes"], "cheaters": r["all"]["cheaters"],
                                    "accused": r["all"]["legit_yes"], "legit": r["all"]["legit"],
                                    "accused_reviewed": r["reviewed"]["legit_yes"],
                                    "legit_reviewed": r["reviewed"]["legit"], "precision": r["all"]["precision"],
                                    "val_false_alarms": r["val_false_alarms"]}
        half = [k for k in rules if k.endswith("50% line")][0]
        if key in rules[half]:
            r = rules[half][key]
            out[label]["50"] = {"rule": half, "caught": r["all"]["cheaters_yes"], "accused": r["all"]["legit_yes"],
                                "accused_reviewed": r["reviewed"]["legit_yes"], "precision": r["all"]["precision"],
                                "val_false_alarms": r["val_false_alarms"]}
    return out


def fig_lines(cc: dict) -> None:
    run = SUP["Supervised CNN"]
    att = pd.read_parquet(RUNS / run / "test_attention.parquet")
    bags = att.groupby(["match_id", "attacker"]).agg(logit=("bag_logit", "first"), cheater=("cheater", "first"))
    rules = jsonl(RUNS / run / "test_cutoffs.jsonl")[0]["rules"]
    lines = {r: rules[f"{r} false alarms"]["cnn_mil"]["line"] for r in ("1%", "5%")}
    c = cc["Supervised CNN"]
    bins = np.linspace(bags["logit"].min(), bags["logit"].max(), 60)
    fig, axes = plt.subplots(2, 1, figsize=(W, 2.9), sharex=True, gridspec_kw={"hspace": 0.55})
    for ax, sel, color, title in (
            (axes[0], bags["cheater"] == 0, BLUE,
             f"Legit players ({c['1%']['legit']}): {c['1%']['accused']} above the 1% line, "
             f"{c['5%']['accused']} above the 5% line"),
            (axes[1], bags["cheater"] == 1, ORANGE,
             f"Cheaters ({c['1%']['cheaters']}): {c['1%']['caught']} above the 1% line, "
             f"{c['5%']['caught']} above the 5% line")):
        ax.hist(bags.loc[sel, "logit"], bins=bins, color=color, edgecolor="white", linewidth=0.4)
        for r, v in lines.items():
            ax.axvline(v, color=TEXT, lw=0.9)
            ax.text(v, ax.get_ylim()[1], f" {r} line", fontsize=7, va="top", ha="left" if r == "1%" else "right")
        ax.set_title(title, fontsize=8.5)
        ax.set_ylabel("player-matches")
        ax.grid(axis="x", visible=False)
    axes[1].set_xlabel("Supervised CNN output (higher = more suspicious)")
    save(fig, "lines")


def row_positions(labels: list[str], groups: list[str]) -> list[float]:
    y, pos, prev = 0.0, [], groups[0]
    for g in groups:
        if g != prev:
            y += 0.7
            prev = g
        pos.append(y)
        y += 1
    return pos


def paired_bars(cc: dict, labels: list[str], rules: list[tuple[str, str, str]], name: str, height: float) -> None:
    groups = [cc[l]["group"] for l in labels]
    y = np.array(row_positions(labels, groups))
    fig, axes = plt.subplots(1, 2, figsize=(W, height), sharey=True, gridspec_kw={"wspace": 0.08})
    n = len(rules)
    bh = 0.8 / n
    for ax, (key, total, title) in zip(axes, (("caught", cc[labels[0]]["1%"]["cheaters"], "Cheaters caught"),
                                               ("accused", cc[labels[0]]["1%"]["legit"], "Legit wrongly accused"))):
        top = max(cc[l][r][key] for l in labels for r, _, _ in rules)
        ax.set_xlim(0, top * 1.22)
        for k, (r, lab, color) in enumerate(rules):
            vals = [cc[l][r][key] for l in labels]
            yy = y - 0.4 + bh * (k + 0.5)
            ax.barh(yy, vals, height=bh * 0.92, color=color, edgecolor="white", linewidth=0.6, label=lab)
            for yi, v in zip(yy, vals):
                ax.text(v + top * 0.015, yi, str(v), va="center", fontsize=6.8)
        ax.set_title(f"{title} (of {total})")
        ax.grid(axis="y", visible=False)
    caught, accused = (np.array([cc[l]["5%"][key] for l in labels]) for key in ("caught", "accused"))
    axes[0].set_yticks(y, [f"{l}  #{1 + (caught > c).sum()}" for l, c in zip(labels, caught)])
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    for rows, color, lab in ((y[caught == caught.max()], RED, "most cheaters caught, 5% line"),
                             (y[accused == accused.min()], PURPLE, "fewest legit accused, 5% line")):
        box_rows(fig, axes, rows, color)
        handles.append(Rectangle((0, 0), 1, 1, fill=False, ec=color, lw=1.3))
        names.append(lab)
    fig.legend(handles, names, loc="upper center", ncol=n + 2, bbox_to_anchor=(0.42, 0.985), handlelength=1,
               columnspacing=1.2, fontsize=7.5)
    save(fig, name)


# Outlines whole model rows, name included, across both panels.
def box_rows(fig: plt.Figure, axes, rows, color: str) -> None:
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted().transform
    left = min(to_fig(t.get_window_extent())[0, 0] for t in axes[0].get_yticklabels()) - 0.008
    right = axes[1].get_position().x1 + 0.006
    for r in rows:
        low, high = (to_fig(axes[0].transData.transform((0, v)))[1] for v in (r + 0.44, r - 0.44))
        fig.add_artist(Rectangle((left, low), right - left, high - low, fill=False, ec=color, lw=1.3))


def fig_headline(cc: dict) -> None:
    paired_bars(cc, [s[0] for s in SCORED],
                [("1%", "1% line (fixed on val)", BLUE), ("5%", "5% line (fixed on val)", ORANGE)],
                "headline", 5.0)


def fig_context(cc: dict) -> None:
    pairs = [("Simple baseline", "Simple baseline, 17 channels"),
             ("Transformer autoencoder", "Transformer autoencoder, context channels"),
             ("Transformer fitted", "Transformer fitted, context channels")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(pairs))
    for ax, key, title in ((axes[0], "caught", "Cheaters caught at the 5% line (of 188)"),
                           (axes[1], "accused", "Legit wrongly accused at the 5% line (of 901)")):
        top = max(cc[l]["5%"][key] for p in pairs for l in p)
        ax.set_xlim(0, top * 1.22)
        for k, (lab, color) in enumerate((("9 channels", BLUE), ("17 channels", AQUA))):
            vals = [cc[p[k]]["5%"][key] for p in pairs]
            yy = y - 0.2 + 0.4 * k
            ax.barh(yy, vals, height=0.37, color=color, edgecolor="white", linewidth=0.6, label=lab)
            for yi, v in zip(yy, vals):
                ax.text(v + top * 0.015, yi, str(v), va="center", fontsize=6.8)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, ["Simple baseline", "Transformer autoencoder", "Transformer fitted"])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.1),
               handlelength=1)
    save(fig, "context")


def test_metrics() -> dict:
    out = {}
    for label, run, key, group, family in SCORED:
        k = EVAL_KEY["ae"][run] if key == "ae" else key
        d = jsonl(RUNS / run / "test_eval.jsonl")[0]
        out[label] = {g: {**d["groups"][g]["models"][k]["metrics"], "ci95": d["groups"][g]["models"][k]["ci95"],
                          "chance": d["groups"][g]["chance"]["pr_auc"], "n_bags": d["groups"][g]["n_bags"],
                          "n_cheaters": d["groups"][g]["n_cheaters"]} for g in ("reviewed", "all")}
    return out


def fig_pr_auc(tm: dict) -> None:
    labels = [s[0] for s in SCORED]
    y = np.array(row_positions(labels, [s[3] for s in SCORED]))
    for g, title, name in (("reviewed", "Hand-checked test matches", "pr_auc_checked"),
                           ("all", "All test matches", "pr_auc_all")):
        fig, ax = plt.subplots(figsize=(W, 3.2))
        v = np.array([tm[l][g]["pr_auc"] for l in labels])
        ci = np.array([tm[l][g]["ci95"]["pr_auc"] for l in labels])
        ax.errorbar(v, y, xerr=[v - ci[:, 0], ci[:, 1] - v], fmt="o", ms=4.5, color=BLUE, ecolor=BLUE,
                    elinewidth=1, capsize=0, mec="white", mew=0.8)
        ax.axvline(tm[labels[0]][g]["chance"], color=TEXT2, lw=0.8)
        ax.text(tm[labels[0]][g]["chance"], y[-1] + 1.1, " random guessing", fontsize=6.8, color=TEXT2,
                va="center")
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.set_xlabel("PR-AUC with 95% interval")
        ax.grid(axis="y", visible=False)
        ax.set_yticks(y, labels)
        ax.set_ylim(y[-1] + 1.6, -0.6)
        save(fig, name)


def terciles() -> dict:
    out = {}
    for label in ("Supervised CNN", "Supervised GRU", "Supervised Transformer"):
        d = jsonl(RUNS / SUP[label] / "test_eval.jsonl")[0]["rank_terciles"]
        key = {"Supervised CNN": "cnn_mil", "Supervised GRU": "gru_mil", "Supervised Transformer": "tf_mil"}[label]
        for band, b in d.items():
            out.setdefault(band, {"n_bags": b["n_bags"], "n_cheaters": b["n_cheaters"], "pr_auc": {}})
            out[band]["pr_auc"][label] = b["models"][key]["pr_auc"]
            out[band]["pr_auc"]["Simple baseline"] = b["models"]["logreg"]["pr_auc"]
    return out


def fig_terciles(tc: dict) -> None:
    bands = list(tc)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1.2]})
    share = [tc[b]["n_cheaters"] / tc[b]["n_bags"] for b in bands]
    ticks = ["{} third\n{:,}–{:,}".format(third, *map(int, b.split("-")))
             for third, b in zip(("lowest", "middle", "highest"), bands)]
    ax = axes[0]
    ax.bar(range(3), [100 * s for s in share], width=0.55, color=BLUE)
    for i, b in enumerate(bands):
        ax.text(i, 100 * share[i] + 0.8, f"{share[i]:.1%}\n{tc[b]['n_cheaters']} of {tc[b]['n_bags']}", ha="center",
                fontsize=7)
    ax.set_xticks(range(3), ticks)
    ax.set_xlabel("matches by CS Rating")
    ax.set_ylabel("cheaters, % of player-matches")
    ax.set_ylim(0, 45)
    ax.set_title("Share of cheaters")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    series = [("Supervised CNN", BLUE), ("Supervised GRU", ORANGE), ("Supervised Transformer", AQUA),
              ("Simple baseline", GRAY)]
    for k, (lab, color) in enumerate(series):
        ax.plot(np.arange(3) - 0.24 + 0.16 * k, [tc[b]["pr_auc"][lab] for b in bands], "o", ms=5, color=color,
                mec="white", mew=0.8, label=lab)
    for i in range(3):
        ax.plot([i - 0.32, i + 0.32], [share[i]] * 2, color=TEXT, lw=0.9)
    ax.text(2.36, share[2], "random\nguessing", fontsize=6.5, color=TEXT2, va="center")
    ax.set_xticks(range(3), ticks)
    ax.set_xlabel("matches by CS Rating")
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1)
    ax.set_title("PR-AUC within each third")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.2)
    save(fig, "terciles")


def fig_compute(st: dict) -> None:
    labels = list(st)
    groups = ["Autoencoder" if "Supervised" not in l and "fitted" not in l else "Supervised" for l in labels]
    y = np.array(row_positions(labels, groups))
    fig, ax = plt.subplots(figsize=(W, 4.4))
    tot = np.array([st[l]["total_min"] for l in labels])
    best = np.array([st[l]["min_to_best"] for l in labels])
    ax.barh(y, tot, height=0.6, color="#b6d5f8", label="total training time")
    ax.plot(best, y, "o", ms=4.5, color=ORANGE, mec="white", mew=0.8, label="time to the saved (best) model")
    for yi, l in zip(y, labels):
        hw = " · V100" if "V100" in st[l]["gpu"] else ""
        ax.text(st[l]["total_min"] + 3, yi, f"{st[l]['params']:,} params{hw}", va="center", fontsize=6.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 300)
    ax.set_xlabel("minutes")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "compute")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    numbers = dataset_counts()
    fig_pipeline()
    fig_models()
    fig_datasets(numbers)
    numbers["example_window"] = fig_window()
    numbers["around_kill"] = fig_around_kill()
    fig_test1()
    pce = per_channel_errors()
    numbers["per_channel_val_mse"] = {"channels": CHANNELS, **pce}
    fig_channel_error(pce)
    numbers["raw_share_left"] = fig_raw(pce)
    fig_supervised_curves()
    numbers["ae_check"] = ae_check()
    fig_rebuild_vs_flags(numbers["ae_check"])
    numbers["cutoffs"] = cutoff_counts()
    fig_lines(numbers["cutoffs"])
    fig_headline(numbers["cutoffs"])
    fig_context(numbers["cutoffs"])
    numbers["test"] = test_metrics()
    fig_pr_auc(numbers["test"])
    numbers["terciles"] = terciles()
    fig_terciles(numbers["terciles"])
    numbers["runs"] = {**{l: run_stats(r, False) for l, r in AE.items()},
                       **{l: run_stats(r, True) for l, r in SUP.items()}}
    numbers["runs_raw"] = {l: run_stats(r, False) for l, r in RAW_AE.items()}
    fig_compute(numbers["runs"])
    (OUT.parent / "numbers.json").write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
