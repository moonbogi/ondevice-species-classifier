import argparse
import csv
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from train.configs import get_config
from train.dataset import get_datasets
from train.evaluate import evaluate, get_device
from train.model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def warmup_cosine(total_steps, warmup_steps):
    # linear warmup from ~0 to the base lr, then cosine decay to 0, stepped per batch
    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return lr_factor


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    loss_sum = 0.0
    correct = total = 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    # train acc is measured on augmented crops, so it's not directly comparable to val
    return {"loss": loss_sum / total, "top1": 100.0 * correct / total}


def log(msg, log_path):
    print(msg)
    with open(log_path, "a") as f:
        f.write(msg + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="continue from checkpoints/<config>/last.pt")
    args = parser.parse_args()

    cfg = get_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    ckpt_dir = os.path.join("checkpoints", cfg["name"])
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"train_{cfg['name']}.log")
    history_path = os.path.join("logs", f"train_{cfg['name']}_history.csv")

    datasets = get_datasets(seed=cfg["seed"])
    # seeded generator fixes the shuffle order and the per-worker augmentation seeds
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(datasets["train"], batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], generator=generator,
                              drop_last=True, persistent_workers=True)
    # persistent workers: on macOS spawning workers is slow, so don't restart them every val pass
    val_loader = DataLoader(datasets["val"], batch_size=64, shuffle=False,
                            num_workers=cfg["num_workers"], persistent_workers=True)

    model = build_model(pretrained=True).to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch))

    start_epoch, best_top1, history = 0, 0.0, []
    if args.resume:
        ckpt = torch.load(os.path.join(ckpt_dir, "last.pt"), map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_top1, history = ckpt["epoch"] + 1, ckpt["best_top1"], ckpt["history"]
        log(f"resumed from epoch {ckpt['epoch']}, best val top1 {best_top1:.2f}", log_path)

    log(f"config: {cfg}", log_path)
    log(f"device: {device}, train {len(datasets['train'])}, val {len(datasets['val'])}, "
        f"{steps_per_epoch} steps/epoch", log_path)

    for epoch in range(start_epoch, cfg["epochs"]):
        start = time.time()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device)
        train_time = time.time() - start
        val_metrics = evaluate(model, val_loader, device)
        epoch_time = time.time() - start

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_top1": train_metrics["top1"],
            "val_loss": val_metrics["loss"],
            "val_top1": val_metrics["top1"],
            "val_top5": val_metrics["top5"],
            "epoch_time_s": epoch_time,
        }
        history.append(row)
        log(f"epoch {epoch + 1}/{cfg['epochs']}  train loss {row['train_loss']:.4f} top1 {row['train_top1']:.2f}  "
            f"val loss {row['val_loss']:.4f} top1 {row['val_top1']:.2f} top5 {row['val_top5']:.2f}  "
            f"train {train_time:.0f}s, total {epoch_time:.0f}s", log_path)

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_top1": max(best_top1, row["val_top1"]),
            "history": history,
            "config": cfg,
        }
        if row["val_top1"] > best_top1:
            best_top1 = row["val_top1"]
            torch.save(state, os.path.join(ckpt_dir, "best.pt"))
            log(f"  new best val top1 {best_top1:.2f}, saved best.pt", log_path)
        torch.save(state, os.path.join(ckpt_dir, "last.pt"))

        # rewrite the whole history each epoch so it stays consistent after a resume
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

    log(f"done, best val top1 {best_top1:.2f}", log_path)


if __name__ == "__main__":
    main()
