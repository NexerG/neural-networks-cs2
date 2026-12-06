import argparse
import json
import logging
import math
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from data.windows import fit_norm, load_split
from features.channels import CHANNELS, CHANNELS_32HZ, CONTEXT_CHANNELS, cs2_to_32hz
from models.cnn_ae import CnnAutoencoder
from models.gru_ae import GruAutoencoder
from models.tf_ae import TransformerAutoencoder

log = logging.getLogger("train")


def setup_logging(log_path: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Builds the autoencoder named by model.type (default cnn).
def build_model(n_channels: int, mcfg: dict) -> torch.nn.Module:
    if mcfg.get("type") == "gru":
        return GruAutoencoder(n_channels, mcfg["hidden"], mcfg["latent"], mcfg["layers"])
    if mcfg.get("type") == "transformer":
        return TransformerAutoencoder(n_channels, mcfg["d_model"], mcfg["heads"], mcfg["ff"], mcfg["layers"],
                                      mcfg["latent"], mcfg.get("n_out", n_channels))
    return CnnAutoencoder(n_channels, mcfg["width"], mcfg["latent"], mcfg["dilations"])


# Mean squared reconstruction error per element over x (n, window, channel).
@torch.no_grad()
def evaluate(model: torch.nn.Module, x: torch.Tensor, batch_size: int) -> float:
    model.eval()
    total, count = torch.zeros((), device=x.device), 0
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        out = model(xb)
        total += F.mse_loss(out, xb[..., :out.shape[-1]], reduction="sum")
        count += out.numel()
    model.train()
    return total.item() / count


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
    manifest = json.loads(Path(paths["manifest"]).read_text())
    windows_dir = Path(paths["windows_dir"])
    channels = CHANNELS + CONTEXT_CHANNELS if cfg.get("data", {}).get("context", False) else CHANNELS
    x_train = load_split(windows_dir, manifest["splits"]["train"], len(channels))
    x_val = load_split(windows_dir, manifest["splits"]["val"], len(channels))
    rate_32hz = cfg.get("data", {}).get("rate_32hz", False)
    if rate_32hz:
        x_train, x_val = cs2_to_32hz(x_train), cs2_to_32hz(x_val)
    mean, std = fit_norm(x_train)
    if cfg.get("data", {}).get("raw", False):
        mean, std = np.zeros_like(mean), np.ones_like(std)
    (run_dir / "norm_stats.json").write_text(json.dumps(
        {"channels": CHANNELS_32HZ if rate_32hz else channels, "mean": mean.tolist(), "std": std.tolist()}, indent=1))
    x_train = torch.from_numpy((x_train - mean) / std).to(device)  # (n, window, channel)
    x_val = torch.from_numpy((x_val - mean) / std).to(device)
    log.info(f"data: train {tuple(x_train.shape)} val {tuple(x_val.shape)} | loaded in {hms(time.monotonic() - t_load)}")

    model = build_model(x_train.shape[2], mcfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    log.info(f"model: {sum(p.numel() for p in model.parameters()):,} parameters | {mcfg} | {tcfg}")

    bs, log_every = tcfg["batch_size"], tcfg["log_every"]
    budget = tcfg["time_budget_min"] * 60
    patience_s = tcfg.get("patience_min", 0) * 60
    steps_per_epoch = math.ceil(len(x_train) / bs)
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    best, best_epoch, best_t, step, epoch, stopped = float("inf"), 0, 0.0, 0, 0, False
    metrics = (run_dir / "metrics.jsonl").open("a")
    t0 = time.monotonic()
    while not stopped:
        epoch += 1
        t_epoch = t_log = time.monotonic()
        perm = torch.randperm(len(x_train), device=device, generator=gen)
        epoch_loss = torch.zeros((), device=device)
        log_loss = torch.zeros((), device=device)
        for b in range(steps_per_epoch):
            xb = x_train[perm[b * bs:(b + 1) * bs]]
            out = model(xb)
            loss = F.mse_loss(out, xb[..., :out.shape[-1]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_loss += loss.detach()
            log_loss += loss.detach()
            step += 1
            elapsed = time.monotonic() - t0
            if (b + 1) % log_every == 0:
                dt = time.monotonic() - t_log
                log.info(f"epoch {epoch} step {b + 1}/{steps_per_epoch} loss {log_loss.item() / log_every:.4f} | "
                         f"{log_every * bs / dt:,.0f} win/s | epoch eta {hms(dt / log_every * (steps_per_epoch - b - 1))} | "
                         f"{hms(elapsed)}/{hms(budget)} | gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
                log_loss.zero_()
                t_log = time.monotonic()

        # epoch end: validate, record, checkpoint; stop on budget or patience
        val_loss = evaluate(model, x_val, bs)
        elapsed = time.monotonic() - t0
        improved = val_loss < best
        reason = ("time_budget" if elapsed >= budget else
                  "no_improvement" if not improved and patience_s and elapsed - best_t >= patience_s else None)
        stopped = reason is not None
        train_loss = epoch_loss.item() / (b + 1)
        metrics.write(json.dumps({"epoch": epoch, "epoch_fraction": round((b + 1) / steps_per_epoch, 4),
                                  "step": step, "train_loss": train_loss, "val_loss": val_loss,
                                  "epoch_s": round(time.monotonic() - t_epoch, 1), "elapsed_s": round(elapsed, 1),
                                  "stopped": reason}) + "\n")
        metrics.flush()
        log.info(f"epoch {epoch} done | train {train_loss:.4f} val {val_loss:.4f} | "
                 f"{hms(time.monotonic() - t_epoch)} | {hms(elapsed)}/{hms(budget)}")
        ckpt = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "step": step,
                "val_loss": val_loss}
        torch.save(ckpt, run_dir / "last.pt")
        if improved:
            best, best_epoch, best_t = val_loss, epoch, elapsed
            torch.save(ckpt, run_dir / "best.pt")

    metrics.close()
    log.info(f"stopped on {reason.replace('_', ' ')} after {epoch} epochs ({step} steps) | training time "
             f"{hms(time.monotonic() - t0)} | best val {best:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
