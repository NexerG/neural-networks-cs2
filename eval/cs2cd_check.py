import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

from eval.csgo_check import FIXED_FPR, PRECISION_AT, player_metrics, window_errors
from eval.summarise_run import table
from features.channels import CHANNELS
from train.train_ae import build_model

FLAG_PERCENTILE = 99
META = ["match_id", "attacker", "cheater", "avg_rank"]


# Windows and meta of every shard in a directory. Returns (n, window, channel) and a meta frame.
def load_shards(files: list[Path], cols: list[str], n_channels: int = len(CHANNELS)) -> tuple[np.ndarray, pd.DataFrame]:
    tables = [pq.read_table(f, columns=cols + ["x"]) for f in files]
    tables = [t for t in tables if t.num_rows]
    x = np.concatenate([t.column("x").combine_chunks().flatten().to_numpy().reshape(t.num_rows, -1, n_channels)
                        for t in tables])
    meta = pd.concat([t.drop(["x"]).to_pandas() for t in tables], ignore_index=True)
    return x, meta


# Mean window error per (match, killer). Returns a frame with one row per player-match.
def player_matches(meta: pd.DataFrame, err: np.ndarray, cols: list[str]) -> pd.DataFrame:
    return meta.assign(err=err).groupby(["match_id", "attacker"], as_index=False).agg(
        score=("err", "mean"), **{c: (c, "first") for c in cols})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    n_ch = len(json.loads((Path(args.runs[0]) / "norm_stats.json").read_text())["channels"])
    x_cd, meta_cd = load_shards(sorted(Path(args.windows).glob("*.parquet")), META, n_ch)

    ranking, flags, shift, ranks = [], [], [], []
    for run in args.runs:
        run_dir = Path(run)
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        paths, bs, name = cfg["paths"], cfg["train"]["batch_size"], f"`{run_dir.name}`"
        norm = json.loads((run_dir / "norm_stats.json").read_text())
        mean, std = torch.tensor(norm["mean"]).cuda(), torch.tensor(norm["std"]).cuda()
        model = build_model(len(norm["channels"]), cfg["model"]).cuda()
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cuda")["model"])
        model.eval()

        # flag threshold from CSDS val player-matches
        val_ids = json.loads(Path(paths["manifest"]).read_text())["splits"]["val"]
        x_val, meta_val = load_shards([Path(paths["windows_dir"]) / f"{m}.parquet" for m in val_ids],
                                      ["match_id", "attacker"], len(norm["channels"]))
        err_val = window_errors(model, x_val, mean, std, bs)
        pm_val = player_matches(meta_val, err_val, [])
        threshold = np.percentile(pm_val["score"], FLAG_PERCENTILE)

        err = window_errors(model, x_cd, mean, std, bs)
        pm = player_matches(meta_cd, err, ["cheater", "avg_rank"])
        pm["flag"] = pm["score"] > threshold
        groups = {"reviewed": pm[pm["match_id"].str.startswith("w")], "all": pm}

        result = {"run": run_dir.name, "score": "mean_window_mse", "threshold": threshold,
                  "csds_val_flag_rate": float((pm_val["score"] > threshold).mean()), "groups": {}}
        for g, d in groups.items():
            y, s = d["cheater"].to_numpy(), d["score"].to_numpy()
            m = player_metrics(s, y)
            prev = y.mean()
            chance = {"pr_auc": prev, "roc_auc": 0.5, **{f"precision@{k}": prev for k in PRECISION_AT},
                      f"recall@fpr{FIXED_FPR}": FIXED_FPR}
            result["groups"][g] = {"n_player_matches": len(d), "n_cheaters": int(y.sum()), "metrics": m,
                                   "chance": chance, "flag_rate_cheaters": d.loc[y == 1, "flag"].mean(),
                                   "flag_rate_legit": d.loc[y == 0, "flag"].mean()}
            ranking.append([name, g, len(d), int(y.sum())] + [f"{m[k]:.4f}" for k in m])
            ranking.append(["chance", g, len(d), int(y.sum())] + [f"{chance[k]:.4f}" for k in m])
            flags.append([name, g, f"{threshold:.5f}", f"{result['csds_val_flag_rate']:.1%}",
                          f"{d.loc[y == 1, 'flag'].mean():.1%}", f"{d.loc[y == 0, 'flag'].mean():.1%}"])

            # Premier matches by CS Rating tercile of the match
            premier = d[d["avg_rank"] > 0]
            edges = np.quantile(premier.groupby("match_id")["avg_rank"].first(), [0, 1 / 3, 2 / 3, 1])
            result["groups"][g]["rank_terciles"] = {}
            for t, (lo, hi) in enumerate(zip(edges, edges[1:])):
                r = premier[(premier["avg_rank"] >= lo) & ((premier["avg_rank"] < hi) | (t == 2))]
                yr = r["cheater"].to_numpy()
                mr = player_metrics(r["score"].to_numpy(), yr)
                fc, fl = r.loc[yr == 1, "flag"].mean(), r.loc[yr == 0, "flag"].mean()
                result["groups"][g]["rank_terciles"][f"{lo:.0f}-{hi:.0f}"] = {
                    "n_player_matches": len(r), "n_cheaters": int(yr.sum()), "metrics": mr,
                    "prevalence": yr.mean(), "flag_rate_cheaters": fc, "flag_rate_legit": fl}
                ranks.append([name, g, f"{lo:.0f}-{hi:.0f}", len(r), int(yr.sum()), f"{yr.mean():.4f}"] +
                             [f"{mr[k]:.4f}" for k in mr] + [f"{fc:.1%}", f"{fl:.1%}"])
        result["median_window_mse"] = {"csds_val": np.median(err_val),
                                       "cs2cd_legit": np.median(err[meta_cd["cheater"] == 0]),
                                       "cs2cd_cheaters": np.median(err[meta_cd["cheater"] == 1])}
        shift.append([name] + [f"{v:.5f}" for v in result["median_window_mse"].values()])
        with (run_dir / "cs2cd_check.jsonl").open("w") as f:
            f.write(json.dumps(result, default=float) + "\n")

    keys = list(result["groups"]["all"]["metrics"])
    print("## Player-match ranking, CS2CD\n" + table(["Run", "Group", "Player-matches", "Cheaters"] + keys, ranking))
    print(f"\n## Flagged above the CSDS val {FLAG_PERCENTILE}th percentile\n" +
          table(["Run", "Group", "Threshold", "CSDS val", "CS2CD cheaters", "CS2CD legit"], flags))
    print("\n## Premier matches by CS Rating tercile\n" +
          table(["Run", "Group", "CS Rating", "Player-matches", "Cheaters", "Chance PR-AUC"] + keys +
                ["Flagged cheaters", "Flagged legit"], ranks))
    print("\n## Median window MSE\n" + table(["Run", "CSDS val", "CS2CD legit", "CS2CD cheaters"], shift))


if __name__ == "__main__":
    main()
