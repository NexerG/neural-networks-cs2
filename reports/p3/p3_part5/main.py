import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
import yaml
from sklearn.metrics import average_precision_score

from eval.cs2cd_check import load_shards
from ingest.extract_cs2cd import extract_match, match_files
from train.train_mil import BAG_COLS, bag_outputs, build_bags, build_mil

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NETWORKS = {"Supervised CNN": "20261122-210637_cnn_mil",
            "Supervised CNN, unscaled inputs": "20261123-005226_cnn_mil",
            "dil_1_32 fitted": "20261125-163200_cnn_mil_ae_init",
            "Supervised GRU": "20261201-162513_gru_mil",
            "GRU fitted": "20261201-165725_gru_mil_ae_init",
            "Supervised Transformer": "20261201-184735_tf_mil",
            "Transformer fitted": "20261202-162647_tf_mil_ae_init",
            "Transformer fitted, context channels": "20261206-203901_tf_mil_ctx_ae_init"}


# Network with its best weights, settings and scaling values.
def load_network(name: str) -> tuple[torch.nn.Module, dict, dict]:
    run = ROOT / "runs" / NETWORKS[name]
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    norm = json.loads((run / "norm_stats.json").read_text())
    model = build_mil(len(norm["channels"]), cfg["model"]).to(DEVICE)
    model.load_state_dict(torch.load(run / "best.pt", map_location=DEVICE)["model"])
    return model, cfg, norm


# Logit (bags,) and attention weights per bag for windows x (n, window, channel).
def score(name: str, x: np.ndarray, idx: torch.Tensor) -> tuple[np.ndarray, list[torch.Tensor]]:
    model, cfg, norm = load_network(name)
    xt = torch.from_numpy((x - np.float32(norm["mean"])) / np.float32(norm["std"])).to(DEVICE)
    logits, attn = bag_outputs(model, xt, idx.to(DEVICE), cfg["train"]["bags_per_batch"])
    return logits.cpu().numpy(), attn


# Saved logit line that 5% of the validation non-cheaters exceed; None if the run has none.
def line_5pct(name: str) -> float | None:
    f = ROOT / "runs" / NETWORKS[name] / "test_cutoffs.jsonl"
    if not f.exists():
        return None
    rule = json.loads(f.read_text())["rules"]["5% false alarms"]
    return next(v["line"] for k, v in rule.items() if k.endswith("_mil"))


# Scores every player of one raw match file.
def demo(match_id: str, name: str) -> None:
    context = "context" in name
    cfg = yaml.safe_load((ROOT / "configs" / f"extract_cs2cd{'_ctx' if context else ''}.yaml").read_text())
    files = dict(match_files(ROOT / cfg["cs2cd_root"]))
    if match_id not in files:
        raise SystemExit(f"match {match_id} not found under {cfg['cs2cd_root']}; available: {', '.join(files)}")
    table, _ = extract_match(match_id, files[match_id], cfg["ticks_before"], cfg["ticks_after"], context)
    if table is None:
        raise SystemExit(f"match {match_id} does not have 10 players")
    meta = table.drop(["x"]).to_pandas()
    x = table.column("x").combine_chunks().flatten().to_numpy().reshape(len(meta), cfg["ticks_before"] + cfg["ticks_after"], -1)
    idx, y, keys = build_bags(meta)
    logit, attn = score(name, x, idx)

    players = pd.DataFrame({"player slot": keys["attacker"], "kills used": (idx >= 0).sum(dim=1).numpy(),
                            "cheating score": (1 / (1 + np.exp(-logit))).round(3)})
    if line_5pct(name) is not None:
        players["flagged (5% line)"] = np.where(logit > line_5pct(name), "yes", "no")
    players["label"] = np.where(y.numpy() == 1, "cheater", "non-cheater")
    print(f"match {match_id} on {meta['map'].iat[0]}, {len(meta)} kill windows | {name} on {DEVICE}\n")
    print(players.sort_values("cheating score", ascending=False).to_string(index=False))

    top = int(logit.argmax())
    kills = meta.iloc[idx[top][idx[top] >= 0].numpy()][["round", "kill_tick", "victim", "weapon", "headshot"]]
    kills = kills.assign(weight=attn[top].numpy().round(3)).sort_values("weight", ascending=False)
    print(f"\nkills of player slot {keys['attacker'].iat[top]} that weighed most (all weights add up to 1)\n")
    print(kills.head(5).to_string(index=False))


# Scores the test part and compares PR-AUC with the saved results.
def evaluate(names: list[str]) -> None:
    rows = {}
    for name in names:
        run = ROOT / "runs" / NETWORKS[name]
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        n_ch = len(json.loads((run / "norm_stats.json").read_text())["channels"])
        test = json.loads((ROOT / cfg["paths"]["manifest"]).read_text())["splits"]["test"]
        x, meta = load_shards([ROOT / cfg["paths"]["windows_dir"] / f"{m}.parquet" for m in test], BAG_COLS, n_ch)
        idx, y, keys = build_bags(meta)
        logit, _ = score(name, x, idx)
        groups = {"hand-checked": ("reviewed", keys["match_id"].str.startswith("w").to_numpy()),
                  "all": ("all", np.ones(len(y), bool))}
        saved = json.loads((run / "test_eval.jsonl").read_text())["groups"]
        rows[name] = {}
        for label, (group, sel) in groups.items():
            old = next(v for k, v in saved[group]["models"].items() if k.endswith("_mil"))["metrics"]["pr_auc"]
            rows[name][f"{label}, now"] = average_precision_score(y.numpy()[sel], logit[sel])
            rows[name][f"{label}, saved"] = old
        print(f"scored {name}: {len(x)} windows, {len(y)} player-matches, {int(y.sum())} cheaters")
    print(f"\ntest PR-AUC on {DEVICE}\n")
    print(pd.DataFrame(rows).T.to_string(float_format="{:.4f}".format))


def main() -> None:
    ap = argparse.ArgumentParser(description="Cheating scores for CS2 player-matches")
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="score the players of one raw match")
    d.add_argument("--match", default="w101")
    d.add_argument("--model", default="Transformer fitted", choices=NETWORKS)
    e = sub.add_parser("evaluate", help="score the test part and compare with the saved results")
    e.add_argument("--model", choices=NETWORKS, help="one network; all eight if left out")
    args = ap.parse_args()
    if args.command == "demo":
        demo(args.match, args.model)
    else:
        evaluate([args.model] if args.model else list(NETWORKS))


if __name__ == "__main__":
    main()
