import argparse
import json
import logging
import math
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from data.windows import fit_norm
from eval.cs2cd_check import load_shards
from features.channels import CHANNELS, CONTEXT_CHANNELS
from models.cnn_mil import CnnMil
from models.gru_mil import GruMil
from models.tf_mil import TransformerMil
from train.train_ae import hms, seed_everything, setup_logging

BAG_COLS = ["match_id", "attacker", "cheater", "kill_tick"]

log = logging.getLogger("train")


# Bags = (match, killer). Returns padded window indices (bags, max bag) with -1 padding, labels (bags,)
# and one meta row per bag.
def build_bags(meta: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    groups = meta.groupby(["match_id", "attacker"], sort=True).indices
    keys = list(groups)
    longest = max(len(v) for v in groups.values())
    idx = torch.full((len(keys), longest), -1, dtype=torch.long)
    for i, k in enumerate(keys):
        idx[i, :len(groups[k])] = torch.from_numpy(groups[k])
    labels = torch.tensor([meta["cheater"].iat[groups[k][0]] for k in keys], dtype=torch.float32)
    return idx, labels, pd.DataFrame(keys, columns=["match_id", "attacker"])


# One padded batch from windows x (n, window, channel) and bag rows idx (batch, max bag).
def gather(x: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    idx = idx[:, :int((idx >= 0).sum(dim=1).max())]
    mask = idx >= 0
    return x[idx.clamp(min=0)], mask  # (batch, bag, window, channel), (batch, bag)


# Builds the MIL model named by model.type (default cnn).
def build_mil(n_channels: int, mcfg: dict) -> nn.Module:
    if mcfg.get("type") == "gru":
        return GruMil(n_channels, mcfg["hidden"], mcfg["layers"], mcfg["attn_dim"])
    if mcfg.get("type") == "transformer":
        return TransformerMil(n_channels, mcfg["d_model"], mcfg["heads"], mcfg["ff"], mcfg["layers"], mcfg["attn_dim"])
    return CnnMil(n_channels, mcfg["width"], mcfg["dilations"], mcfg["attn_dim"])


# Logits and attention for every bag, in order.
@torch.no_grad()
def bag_outputs(model: nn.Module, x: torch.Tensor, idx: torch.Tensor, batch: int) -> tuple[torch.Tensor, list]:
    model.eval()
    logits, attn = [], []
    for i in range(0, len(idx), batch):
        xb, mask = gather(x, idx[i:i + batch])
        lb, ab = model(xb, mask)
        logits.append(lb)
        attn += [a[m].cpu() for a, m in zip(ab, mask)]
    model.train()
    return torch.cat(logits), attn


# Copies an autoencoder run's encoder weights into model.encoder. Returns (copied, skipped) tensor counts.
def load_ae_encoder(model: nn.Module, ae_dir: Path) -> tuple[int, int]:
    ae_type = yaml.safe_load((ae_dir / "config.yaml").read_text())["model"].get("type")
    prefix = "enc." if ae_type in ("gru", "transformer") else "encoder."
    enc = {k.removeprefix(prefix): v for k, v in torch.load(ae_dir / "best.pt", map_location="cpu")["model"].items()
           if k.startswith(prefix)}
    own = model.encoder.state_dict()
    model.encoder.load_state_dict({k: v for k, v in enc.items() if k in own})
    return len(own), len(enc) - len(own)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg_path = Path(ap.parse_args().config)
    cfg = yaml.safe_load(cfg_path.read_text())
    paths, mcfg, tcfg = cfg["paths"], cfg["model"], cfg["train"]

    run_dir = Path(paths["runs_dir"]) / f"{datetime.now():%Y%m%d-%H%M%S}_{cfg_path.stem}"
    run_dir.mkdir(parents=True)
    setup_logging(run_dir / "train.log")
    seed_everything(cfg["seed"])
    device = torch.device("cuda")
    cfg["env"] = {"config_path": str(cfg_path), "python": platform.python_version(), "torch": str(torch.__version__),
                  "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    log.info(f"run {run_dir.name} | {cfg['env']} | seed {cfg['seed']}")

    # data, standardised with train-only statistics
    t_load = time.monotonic()
    splits = json.loads(Path(paths["manifest"]).read_text())["splits"]
    windows_dir = Path(paths["windows_dir"])
    channels = CHANNELS + CONTEXT_CHANNELS if cfg.get("data", {}).get("context", False) else CHANNELS
    x_train, meta_train = load_shards([windows_dir / f"{m}.parquet" for m in splits["train"]], BAG_COLS, len(channels))
    x_val, meta_val = load_shards([windows_dir / f"{m}.parquet" for m in splits["val"]], BAG_COLS, len(channels))
    mean, std = fit_norm(x_train)
    if cfg.get("data", {}).get("raw", False):
        mean, std = np.zeros_like(mean), np.ones_like(std)
    ae_dir = Path(paths["init_ae_run"]) if paths.get("init_ae_run") else None
    if ae_dir:
        ae_norm = json.loads((ae_dir / "norm_stats.json").read_text())
        assert ae_norm["channels"] == channels
        mean, std = np.array(ae_norm["mean"], dtype=np.float32), np.array(ae_norm["std"], dtype=np.float32)
    (run_dir / "norm_stats.json").write_text(json.dumps(
        {"channels": channels, "mean": mean.tolist(), "std": std.tolist()}, indent=1))
    x_train = torch.from_numpy((x_train - mean) / std).to(device)  # (n, window, channel)
    x_val = torch.from_numpy((x_val - mean) / std).to(device)
    idx_train, y_train, _ = build_bags(meta_train)
    idx_val, y_val, _ = build_bags(meta_val)
    idx_train, y_train, idx_val, y_val = idx_train.to(device), y_train.to(device), idx_val.to(device), y_val.to(device)
    pos_weight = (y_train == 0).sum() / y_train.sum()
    log.info(f"data: train {tuple(x_train.shape)} windows, {len(y_train)} bags ({int(y_train.sum())} cheater) | "
             f"val {tuple(x_val.shape)} windows, {len(y_val)} bags ({int(y_val.sum())} cheater) | "
             f"pos_weight {pos_weight.item():.3f} | loaded in {hms(time.monotonic() - t_load)}")

    model = build_mil(len(channels), mcfg).to(device)
    if ae_dir:
        ae_mcfg = yaml.safe_load((ae_dir / "config.yaml").read_text())["model"]
        shape = {"gru": ("hidden", "layers"), "transformer": ("d_model", "heads", "ff", "layers")}.get(
            mcfg.get("type"), ("width", "dilations"))
        assert ae_mcfg.get("type") == mcfg.get("type")
        assert [ae_mcfg[k] for k in shape] == [mcfg[k] for k in shape]
        copied, skipped = load_ae_encoder(model, ae_dir)
        log.info(f"encoder from {ae_dir}: {copied} tensors copied, {skipped} skipped | norm stats from {ae_dir}")
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    log.info(f"model: {sum(p.numel() for p in model.parameters()):,} parameters | {mcfg} | {tcfg}")

    bs, log_every = tcfg["bags_per_batch"], tcfg["log_every"]
    budget = tcfg["time_budget_min"] * 60
    patience = tcfg.get("patience_epochs")
    patience_s = tcfg.get("patience_min", 0) * 60
    steps_per_epoch = math.ceil(len(y_train) / bs)
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    best, best_epoch, best_t, step, epoch, stopped = -1.0, 0, 0.0, 0, 0, False
    metrics = (run_dir / "metrics.jsonl").open("a")
    t0 = time.monotonic()
    while not stopped:
        epoch += 1
        t_epoch = t_log = time.monotonic()
        perm = torch.randperm(len(y_train), device=device, generator=gen)
        epoch_loss = torch.zeros((), device=device)
        log_loss = torch.zeros((), device=device)
        for b in range(steps_per_epoch):
            rows = perm[b * bs:(b + 1) * bs]
            xb, mask = gather(x_train, idx_train[rows])
            logits, _ = model(xb, mask)
            loss = F.binary_cross_entropy_with_logits(logits, y_train[rows], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_loss += loss.detach()
            log_loss += loss.detach()
            step += 1
            if (b + 1) % log_every == 0:
                dt = time.monotonic() - t_log
                log.info(f"epoch {epoch} step {b + 1}/{steps_per_epoch} loss {log_loss.item() / log_every:.4f} | "
                         f"{log_every * bs / dt:,.0f} bags/s | {hms(time.monotonic() - t0)}/{hms(budget)} | "
                         f"gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
                log_loss.zero_()
                t_log = time.monotonic()

        # epoch end: validate, record, checkpoint; stop on budget or patience
        val_logits, _ = bag_outputs(model, x_val, idx_val, bs)
        val_loss = F.binary_cross_entropy_with_logits(val_logits, y_val, pos_weight=pos_weight).item()
        yv, sv = y_val.cpu().numpy(), val_logits.cpu().numpy()
        val_pr, val_roc = average_precision_score(yv, sv), roc_auc_score(yv, sv)
        elapsed = time.monotonic() - t0
        improved = val_pr > best
        reason = ("time_budget" if elapsed >= budget else
                  "no_improvement" if not improved and (patience and epoch - best_epoch >= patience or
                                                        patience_s and elapsed - best_t >= patience_s) else None)
        stopped = reason is not None
        train_loss = epoch_loss.item() / (b + 1)
        metrics.write(json.dumps({"epoch": epoch, "step": step, "train_loss": train_loss, "val_loss": val_loss,
                                  "val_pr_auc": val_pr, "val_roc_auc": val_roc,
                                  "epoch_s": round(time.monotonic() - t_epoch, 1), "elapsed_s": round(elapsed, 1),
                                  "stopped": reason}) + "\n")
        metrics.flush()
        log.info(f"epoch {epoch} done | train {train_loss:.4f} val {val_loss:.4f} | val PR-AUC {val_pr:.4f} "
                 f"ROC-AUC {val_roc:.4f} | {hms(time.monotonic() - t_epoch)} | {hms(elapsed)}/{hms(budget)}")
        ckpt = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "step": step,
                "val_pr_auc": val_pr}
        torch.save(ckpt, run_dir / "last.pt")
        if improved:
            best, best_epoch, best_t = val_pr, epoch, elapsed
            torch.save(ckpt, run_dir / "best.pt")

    metrics.close()
    log.info(f"stopped on {reason.replace('_', ' ')} after {epoch} epochs ({step} steps) | training time "
             f"{hms(time.monotonic() - t0)} | best val PR-AUC {best:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
