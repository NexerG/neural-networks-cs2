import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from data.windows import load_split
from eval.summarise_run import table
from features.channels import CHANNELS_32HZ, cs2_to_32hz
from train.train_ae import build_model

PRECISION_AT = [100, 500]
FIXED_FPR = 0.01


# Player-level ranking metrics for scores and 0/1 labels, one entry per player.
def player_metrics(score: np.ndarray, label: np.ndarray) -> dict:
    order = np.argsort(score)[::-1]
    fpr, tpr, _ = roc_curve(label, score)
    return {"pr_auc": average_precision_score(label, score), "roc_auc": roc_auc_score(label, score),
            **{f"precision@{k}": label[order[:k]].mean() for k in PRECISION_AT},
            f"recall@fpr{FIXED_FPR}": tpr[fpr <= FIXED_FPR].max()}


# Per-window MSE of the model on raw 32 Hz windows (n, 192, 8). Returns (n,).
@torch.no_grad()
def window_errors(model: torch.nn.Module, x: np.ndarray, mean: torch.Tensor, std: torch.Tensor,
                  batch_size: int) -> np.ndarray:
    out = []
    for i in range(0, len(x), batch_size):
        xb = (torch.from_numpy(x[i:i + batch_size]).cuda() - mean) / std  # (batch, window, channel)
        rec = model(xb)
        out.append(((rec - xb[..., :rec.shape[-1]]) ** 2).mean(dim=(1, 2)).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    run_dir = Path(ap.parse_args().run)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    paths, bs = cfg["paths"], cfg["train"]["batch_size"]
    norm = json.loads((run_dir / "norm_stats.json").read_text())
    mean, std = torch.tensor(norm["mean"]).cuda(), torch.tensor(norm["std"]).cuda()
    model = build_model(len(CHANNELS_32HZ), cfg["model"]).cuda()
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cuda")["model"])
    model.eval()

    # window errors: CS2 val, then every CS:GO window
    val_ids = json.loads(Path(paths["manifest"]).read_text())["splits"]["val"]
    err_cs2 = window_errors(model, cs2_to_32hz(load_split(Path(paths["windows_dir"]), val_ids)), mean, std, bs)
    t = pq.read_table(paths["csgo"])
    x = t.column("x").combine_chunks().flatten().to_numpy().reshape(len(t), -1, len(CHANNELS_32HZ))
    err = window_errors(model, x, mean, std, bs)
    player, label = t.column("player").to_numpy(), t.column("label").to_numpy()

    # player score = mean window error
    n_players = player.max() + 1
    score = np.bincount(player, weights=err, minlength=n_players) / np.bincount(player, minlength=n_players)
    y = np.zeros(n_players, dtype=np.int8)
    y[player] = label
    m = player_metrics(score, y)
    prevalence = y.mean()
    chance = {"pr_auc": prevalence, "roc_auc": 0.5, **{f"precision@{k}": prevalence for k in PRECISION_AT},
              f"recall@fpr{FIXED_FPR}": FIXED_FPR}
    shift = {"cs2_val": np.median(err_cs2), "csgo_legit": np.median(err[label == 0]),
             "csgo_cheaters": np.median(err[label == 1])}

    with (run_dir / "csgo_check.jsonl").open("w") as f:
        f.write(json.dumps({"run": run_dir.name, "score": "mean_window_mse", "n_players": int(n_players),
                            "n_cheaters": int(y.sum()), "metrics": m, "chance": chance,
                            "median_window_mse": shift}, default=float) + "\n")
    keys = list(m)
    print("## Player-level ranking, CS:GO\n" + table(["Run"] + keys, [
        [f"`{run_dir.name}`"] + [f"{m[k]:.4f}" for k in keys], ["chance"] + [f"{chance[k]:.4f}" for k in keys]]))
    print("\n## Median window MSE\n" + table(["Run", "CS2 val", "CS:GO legit", "CS:GO cheaters"], [
        [f"`{run_dir.name}`"] + [f"{v:.5f}" for v in shift.values()]]))


if __name__ == "__main__":
    main()
