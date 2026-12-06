import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

from data.windows import load_split
from features.channels import CHANNELS
from train.train_ae import build_model

TIME_BANDS_MIN = [0, 15, 30, 60, 90]
WORST_SHARES = [10, 100]
WORST_LISTED = 10


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


# Per-window, per-channel squared error of best.pt on the val split. Returns (n, channel) and val meta.
@torch.no_grad()
def val_errors(run_dir: Path, cfg: dict) -> tuple[np.ndarray, dict]:
    paths, mcfg = cfg["paths"], cfg["model"]
    match_ids = json.loads(Path(paths["manifest"]).read_text())["splits"]["val"]
    windows_dir = Path(paths["windows_dir"])
    norm = json.loads((run_dir / "norm_stats.json").read_text())
    mean, std = np.float32(norm["mean"]), np.float32(norm["std"])
    n_ch = len(norm["channels"])
    x = torch.from_numpy((load_split(windows_dir, match_ids, n_ch) - mean) / std).cuda()  # (n, window, channel)
    model = build_model(n_ch, mcfg).cuda()
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cuda")["model"])
    model.eval()
    err = torch.cat([((model(xb) - xb[..., :len(CHANNELS)]) ** 2).mean(dim=1).cpu()
                     for xb in x.split(cfg["train"]["batch_size"])])
    tables = [pq.read_table(windows_dir / f"{m}.parquet", columns=["map", "weapon"]) for m in match_ids]
    meta = {k: [v for t in tables for v in t.column(k).to_pylist()] for k in ("map", "weapon")}
    n_params = sum(p.numel() for p in model.parameters())
    return err.numpy(), {**meta, "n_params": n_params}


def log_stats(run_dir: Path) -> dict:
    text = (run_dir / "train.log").read_text(encoding="utf-8")
    speed = [int(s.replace(",", "")) for s in re.findall(r"([\d,]+) win/s", text)]
    gpu = [float(g) for g in re.findall(r"gpu ([\d.]+) GB", text)]
    return {"speed_median": statistics.median(speed), "speed_min": min(speed), "speed_max": max(speed),
            "gpu_peak": max(gpu), "load": re.search(r"loaded in (\S+)", text).group(1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    results, bands, spikes, channels, shares, worst = [], [], [], {}, [], []
    for run in ap.parse_args().runs:
        run_dir = Path(run)
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        m = [json.loads(line) for line in (run_dir / "metrics.jsonl").open()]
        val = [r["val_loss"] for r in m]
        b = min(range(len(val)), key=val.__getitem__)
        err, meta = val_errors(run_dir, cfg)
        ls = log_stats(run_dir)
        name = run_dir.name

        # results row
        results.append([f"`{name}`", meta["n_params"], len(m), m[-1]["step"], hms(m[-1]["elapsed_s"]),
                        f"{val[b]:.5f} ({m[b]['epoch']}, {hms(m[b]['elapsed_s'])})",
                        f"{statistics.median(val[-100:]):.5f}", f"{m[-1]['train_loss']:.5f}", f"{val[-1]:.5f}",
                        f"{ls['speed_median']:,.0f} ({ls['speed_min']:,}–{ls['speed_max']:,})",
                        f"{ls['gpu_peak']:.2f}", ls["load"], m[-1]["stopped"]])

        # learning curve by elapsed-time band
        edges = TIME_BANDS_MIN + [float("inf")]
        for lo, hi in zip(edges, edges[1:]):
            v = [r["val_loss"] for r in m if lo * 60 <= r["elapsed_s"] < hi * 60]
            label = f"{lo}–{hi}" if hi != float("inf") else f"{lo}+"
            bands.append([f"`{name}`", label, len(v)] + ([f"{statistics.median(v):.5f}", f"{min(v):.5f}",
                                                          f"{max(v):.5f}"] if v else ["–"] * 3))

        after = val[b + 1:]
        spikes.append([f"`{name}`", len(after), sum(v > 2 * val[b] for v in after),
                       f"{max(after):.4f}" if after else "–"])

        # where the error is
        channels[name] = err.mean(axis=0)
        per_window = err.sum(axis=1)
        order = np.argsort(per_window)[::-1]
        shares.append([f"`{name}`", f"{err.mean():.5f}"] +
                      [f"{per_window[order[:k]].sum() / per_window.sum():.1%}" for k in WORST_SHARES])
        for rank, i in enumerate(order[:WORST_LISTED], 1):
            worst.append([f"`{name}`", rank, meta["map"][i], meta["weapon"][i], f"{err[i].mean():.4f}",
                          CHANNELS[int(err[i].argmax())], f"{err[i].max() / err[i].sum():.0%}"])

    print("## Results\n" + table(["Run", "Params", "Epochs", "Steps", "Training time", "Best val MSE (epoch, time)",
                                  "Median val, last 100 ep", "Final train MSE", "Final val MSE",
                                  "Windows/s median (range)", "Peak GPU GB", "Data load", "Stopped"], results))
    print("\n## Val MSE by elapsed time (min)\n" + table(["Run", "Minutes", "Epochs", "Median", "Min", "Max"], bands))
    print("\n## After the best epoch\n" + table(["Run", "Epochs after best", "Val > 2x best", "Max val"], spikes))
    print("\n## Val MSE per channel, best.pt\n" + table(["Channel"] + [f"`{n}`" for n in channels],
                                                       [[f"`{c}`"] + [f"{channels[n][j]:.5f}" for n in channels]
                                                        for j, c in enumerate(CHANNELS)]))
    print("\n## Share of val error in the worst windows, best.pt\n" +
          table(["Run", "Val MSE"] + [f"Worst {k}" for k in WORST_SHARES], shares))
    print("\n## Worst val windows, best.pt\n" +
          table(["Run", "Rank", "Map", "Weapon", "Window MSE", "Top channel", "Top channel share"], worst))


if __name__ == "__main__":
    main()
