import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from eval.csgo_check import window_errors
from eval.cs2cd_check import load_shards
from eval.mil_eval import bag_features
from eval.summarise_run import table
from train.train_ae import build_model
from train.train_mil import BAG_COLS, bag_outputs, build_bags, build_mil

FALSE_ALARMS = [0.01, 0.05]


# MIL logit, AE mean window MSE and logreg score per bag for one split. Returns (scores, labels, reviewed mask).
def split_scores(matches: list[str], windows_dir: Path, mil: torch.nn.Module, key: str, mil_norm: dict,
                 ae: torch.nn.Module, ae_norm: dict, base: tuple[StandardScaler, LogisticRegression], bs: int,
                 n_channels: int) -> tuple[dict, np.ndarray, np.ndarray]:
    x, meta = load_shards([windows_dir / f"{m}.parquet" for m in matches], BAG_COLS, n_channels)
    idx, y, keys = build_bags(meta)
    xt = torch.from_numpy((x - np.float32(mil_norm["mean"])) / np.float32(mil_norm["std"])).cuda()
    mil_score = bag_outputs(mil, xt, idx.cuda(), bs)[0].cpu().numpy()
    del xt
    err = window_errors(ae, x, torch.tensor(ae_norm["mean"]).cuda(), torch.tensor(ae_norm["std"]).cuda(), 256)
    ae_score = np.array([err[r[r >= 0]].mean() for r in idx.numpy()])
    lr_score = base[1].decision_function(base[0].transform(bag_features(x, idx)))
    return ({key: mil_score, "ae": ae_score, "logreg": lr_score}, y.numpy().astype(bool),
            keys["match_id"].str.startswith("w").to_numpy())


# Line above which a share `fa` of the legit scores fall.
def line_at(legit: np.ndarray, fa: float) -> float:
    s = np.sort(legit)
    return float(s[int(np.ceil((1 - fa) * len(s)))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ae-run", required=True)
    args = ap.parse_args()
    run_dir, ae_dir = Path(args.run), Path(args.ae_run)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    paths, mcfg, bs = cfg["paths"], cfg["model"], cfg["train"]["bags_per_batch"]
    splits = json.loads(Path(paths["manifest"]).read_text())["splits"]

    key, name = {"gru": ("gru_mil", "GRU"), "transformer": ("tf_mil", "Transformer")}.get(
        mcfg.get("type"), ("cnn_mil", "CNN"))
    norms = [json.loads((d / "norm_stats.json").read_text()) for d in (run_dir, ae_dir)]
    n_ch = len(norms[0]["channels"])
    mil = build_mil(n_ch, mcfg).cuda()
    mil.load_state_dict(torch.load(run_dir / "best.pt", map_location="cuda")["model"])
    ae_cfg = yaml.safe_load((ae_dir / "config.yaml").read_text())
    ae = build_model(n_ch, ae_cfg["model"]).cuda()
    ae.load_state_dict(torch.load(ae_dir / "best.pt", map_location="cuda")["model"])
    ae.eval()

    # simple baseline: logistic regression on per-bag channel mean and std, fit on train bags
    x_tr, meta_tr = load_shards([Path(paths["windows_dir"]) / f"{m}.parquet" for m in splits["train"]], BAG_COLS, n_ch)
    idx_tr, y_tr, _ = build_bags(meta_tr)
    feats = bag_features(x_tr, idx_tr)
    del x_tr
    scaler = StandardScaler().fit(feats)
    base = (scaler, LogisticRegression(class_weight="balanced", max_iter=1000).fit(
        scaler.transform(feats), y_tr.numpy().astype(int)))

    val, y_val, _ = split_scores(splits["val"], Path(paths["windows_dir"]), mil, key, norms[0], ae, norms[1], base,
                                 bs, n_ch)
    test, y_test, reviewed = split_scores(splits["test"], Path(paths["windows_dir"]), mil, key, norms[0], ae, norms[1],
                                          base, bs, n_ch)

    # cut-off lines, fixed on val
    mil_fa50 = float((val[key][~y_val] > 0).mean())
    rules = {f"{fa:.0%} false alarms": {m: line_at(val[m][~y_val], fa) for m in val} for fa in FALSE_ALARMS}
    rules[f"{name} 50% line"] = {key: 0.0, "ae": line_at(val["ae"][~y_val], mil_fa50),
                                 "logreg": line_at(val["logreg"][~y_val], mil_fa50)}

    result, rows = {"run": run_dir.name, "ae_run": ae_dir.name, f"{key.split('_')[0]}_50_val_false_alarms": mil_fa50,
                    "rules": {}}, []
    for rule, lines in rules.items():
        result["rules"][rule] = {}
        for m, t in lines.items():
            val_fa = float((val[m][~y_val] > t).mean())
            result["rules"][rule][m] = {"line": t, "val_false_alarms": val_fa}
            for g, sel in {"reviewed": reviewed, "all": np.ones(len(y_test), bool)}.items():
                yes, yg = test[m][sel] > t, y_test[sel]
                r = {"cheaters_yes": int(yes[yg].sum()), "cheaters": int(yg.sum()),
                     "legit_yes": int(yes[~yg].sum()), "legit": int((~yg).sum()),
                     "precision": float(yg[yes].mean()) if yes.any() else None}
                result["rules"][rule][m][g] = r
                rows.append([rule, m, g, f"{t:+.4f}", f"{val_fa:.1%}",
                             f"{r['cheaters_yes']}/{r['cheaters']} ({r['cheaters_yes'] / r['cheaters']:.1%})",
                             f"{r['legit_yes']}/{r['legit']} ({r['legit_yes'] / r['legit']:.1%})",
                             "-" if r["precision"] is None else f"{r['precision']:.1%}"])

    (run_dir / "test_cutoffs.jsonl").write_text(json.dumps(result) + "\n")
    print(f"{name} 50% line: {mil_fa50:.1%} of val legit above it")
    print(table(["Rule", "Model", "Group", "Line", "Val false alarms", "Test cheaters yes", "Test legit yes",
                 "Real cheaters among yes"], rows))


if __name__ == "__main__":
    main()
