import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from eval.csgo_check import window_errors
from eval.cs2cd_check import load_shards
from eval.summarise_run import table
from features.channels import CHANNELS
from train.train_ae import build_model
from train.train_mil import BAG_COLS, bag_outputs, build_bags, build_mil

PRECISION_AT = [50, 100]
FIXED_FPR = 0.01
N_BOOT = 1000
SEED = 0
COLS = BAG_COLS + ["avg_rank"]


# Bag-level ranking metrics for scores and 0/1 labels.
def metrics(score: np.ndarray, y: np.ndarray) -> dict:
    order = np.argsort(score)[::-1]
    fpr, tpr, _ = roc_curve(y, score)
    return {"pr_auc": average_precision_score(y, score), "roc_auc": roc_auc_score(y, score),
            **{f"precision@{k}": y[order[:k]].mean() for k in PRECISION_AT},
            f"recall@fpr{FIXED_FPR}": tpr[fpr <= FIXED_FPR].max()}


# 95% intervals of PR-AUC and ROC-AUC, resampling matches with replacement.
def bootstrap(score: np.ndarray, y: np.ndarray, match: np.ndarray, rng: np.random.Generator) -> dict:
    ids = np.unique(match)
    rows = {m: np.flatnonzero(match == m) for m in ids}
    pr, roc = [], []
    for _ in range(N_BOOT):
        r = np.concatenate([rows[m] for m in rng.choice(ids, len(ids))])
        if 0 < y[r].sum() < len(r):
            pr.append(average_precision_score(y[r], score[r]))
            roc.append(roc_auc_score(y[r], score[r]))
    return {"pr_auc": np.percentile(pr, [2.5, 97.5]).tolist(), "roc_auc": np.percentile(roc, [2.5, 97.5]).tolist()}


# Per-bag mean and std of every channel over all its windows and ticks. Returns (bags, 2 * channel).
def bag_features(x: np.ndarray, idx: torch.Tensor) -> np.ndarray:
    m1, m2 = x.mean(axis=1), (x.astype(np.float64) ** 2).mean(axis=1)  # (n, channel)
    feats = []
    for row in idx.numpy():
        w = row[row >= 0]
        mean = m1[w].mean(axis=0)
        feats.append(np.concatenate([mean, np.sqrt(np.maximum(m2[w].mean(axis=0) - mean ** 2, 0))]))
    return np.array(feats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ae-run", required=True)
    args = ap.parse_args()
    run_dir, ae_dir = Path(args.run), Path(args.ae_run)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    paths, mcfg, bs = cfg["paths"], cfg["model"], cfg["train"]["bags_per_batch"]
    splits = json.loads(Path(paths["manifest"]).read_text())["splits"]
    windows_dir = Path(paths["windows_dir"])
    x_test, meta = load_shards([windows_dir / f"{m}.parquet" for m in splits["test"]], COLS)
    idx, y, keys = build_bags(meta)
    y = y.numpy().astype(int)
    first = idx[:, 0].numpy()
    keys["cheater"], keys["avg_rank"] = y, meta["avg_rank"].to_numpy()[first]

    # supervised MIL CNN
    norm = json.loads((run_dir / "norm_stats.json").read_text())
    x = torch.from_numpy((x_test - np.float32(norm["mean"])) / np.float32(norm["std"])).cuda()
    model = build_mil(len(CHANNELS), mcfg).cuda()
    ckpt = torch.load(run_dir / "best.pt", map_location="cuda")
    model.load_state_dict(ckpt["model"])
    logits, attn = bag_outputs(model, x, idx.cuda(), bs)
    del x
    key = {"gru": "gru_mil", "transformer": "tf_mil"}.get(mcfg.get("type"), "cnn_mil")
    scores = {key: logits.cpu().numpy()}
    rows = [(b, w, a.item()) for b, (row, att) in enumerate(zip(idx.numpy(), attn))
            for w, a in zip(row[row >= 0], att)]
    att = pd.DataFrame(rows, columns=["bag", "window", "weight"])
    att = pd.concat([meta.iloc[att["window"]][["match_id", "attacker", "kill_tick", "cheater"]].reset_index(drop=True),
                     att[["weight"]], pd.Series(scores[key][att["bag"]], name="bag_logit")], axis=1)
    att.to_parquet(run_dir / "test_attention.parquet", index=False)

    # autoencoder baseline: mean window MSE per bag
    ae_cfg = yaml.safe_load((ae_dir / "config.yaml").read_text())
    ae_norm = json.loads((ae_dir / "norm_stats.json").read_text())
    ae = build_model(len(CHANNELS), ae_cfg["model"]).cuda()
    ae.load_state_dict(torch.load(ae_dir / "best.pt", map_location="cuda")["model"])
    ae.eval()
    err = window_errors(ae, x_test, torch.tensor(ae_norm["mean"]).cuda(), torch.tensor(ae_norm["std"]).cuda(), 256)
    scores["ae_" + ae_dir.name.split("_", 1)[1]] = np.array([err[r[r >= 0]].mean() for r in idx.numpy()])

    # logistic regression on per-bag channel mean and std, fit on train bags
    x_tr, meta_tr = load_shards([windows_dir / f"{m}.parquet" for m in splits["train"]], BAG_COLS)
    idx_tr, y_tr, _ = build_bags(meta_tr)
    scaler = StandardScaler().fit(bag_features(x_tr, idx_tr))
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(
        scaler.transform(bag_features(x_tr, idx_tr)), y_tr.numpy().astype(int))
    del x_tr
    scores["logreg"] = lr.decision_function(scaler.transform(bag_features(x_test, idx)))

    # metrics per group, with bootstrap intervals over matches
    groups = {"reviewed": keys["match_id"].str.startswith("w").to_numpy(), "all": np.ones(len(keys), bool)}
    rng = np.random.default_rng(SEED)
    result = {"run": run_dir.name, "best_epoch": ckpt["epoch"], "best_val_pr_auc": ckpt["val_pr_auc"],
              "ae_run": ae_dir.name, "n_boot": N_BOOT, "groups": {}}
    ranking, rank_rows = [], []
    for g, sel in groups.items():
        yg, mg = y[sel], keys["match_id"].to_numpy()[sel]
        prev = yg.mean()
        chance = {"pr_auc": prev, "roc_auc": 0.5, **{f"precision@{k}": prev for k in PRECISION_AT},
                  f"recall@fpr{FIXED_FPR}": FIXED_FPR}
        result["groups"][g] = {"n_bags": int(sel.sum()), "n_cheaters": int(yg.sum()), "chance": chance, "models": {}}
        ranking.append(["chance", g, int(sel.sum()), int(yg.sum()), "", ""] + [f"{v:.4f}" for v in chance.values()])
        for name, s in scores.items():
            m, ci = metrics(s[sel], yg), bootstrap(s[sel], yg, mg, rng)
            result["groups"][g]["models"][name] = {"metrics": m, "ci95": ci}
            ranking.append([name, g, int(sel.sum()), int(yg.sum()),
                            f"{ci['pr_auc'][0]:.3f}-{ci['pr_auc'][1]:.3f}", f"{ci['roc_auc'][0]:.3f}-{ci['roc_auc'][1]:.3f}"]
                           + [f"{v:.4f}" for v in m.values()])

    # Premier matches by CS Rating tercile of the match, all test bags
    premier = keys["avg_rank"].to_numpy() > 0
    edges = np.quantile(keys[premier].groupby("match_id")["avg_rank"].first(), [0, 1 / 3, 2 / 3, 1])
    result["rank_terciles"] = {}
    for t, (lo, hi) in enumerate(zip(edges, edges[1:])):
        r = keys["avg_rank"].to_numpy()
        sel = premier & (r >= lo) & ((r < hi) | (t == 2))
        band = f"{lo:.0f}-{hi:.0f}"
        result["rank_terciles"][band] = {"n_bags": int(sel.sum()), "n_cheaters": int(y[sel].sum()), "models": {}}
        for name, s in scores.items():
            pr, roc = average_precision_score(y[sel], s[sel]), roc_auc_score(y[sel], s[sel])
            result["rank_terciles"][band]["models"][name] = {"pr_auc": pr, "roc_auc": roc}
            rank_rows.append([name, band, int(sel.sum()), int(y[sel].sum()), f"{y[sel].mean():.4f}",
                              f"{pr:.4f}", f"{roc:.4f}"])

    (run_dir / "test_eval.jsonl").write_text(json.dumps(result, default=float) + "\n")
    keys_m = list(result["groups"]["all"]["chance"])
    print(f"best.pt: epoch {ckpt['epoch']}, val PR-AUC {ckpt['val_pr_auc']:.4f}")
    print("## Test bags\n" + table(["Model", "Group", "Bags", "Cheaters", "PR-AUC 95% CI", "ROC-AUC 95% CI"] + keys_m,
                                   ranking))
    print("\n## Test Premier bags by CS Rating tercile\n" +
          table(["Model", "CS Rating", "Bags", "Cheaters", "Chance PR-AUC", "PR-AUC", "ROC-AUC"], rank_rows))


if __name__ == "__main__":
    main()
