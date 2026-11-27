import argparse
import csv
import os
import subprocess
from datetime import datetime

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from train.dataset import get_datasets
from train.model import build_model, load_checkpoint

RESULTS_CSV = "results/experiments.csv"
CSV_FIELDS = [
    "timestamp", "git_hash", "variant", "size_mb", "top1", "top5",
    "latency_p50_ms", "latency_p95_ms", "device", "compute_unit", "notes",
]


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct1 = correct5 = total = 0
    loss_sum = 0.0
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        top5 = logits.topk(5, dim=1).indices  # (batch, 5), best guess first
        hits = top5 == labels.unsqueeze(1)
        correct1 += hits[:, 0].sum().item()
        correct5 += hits.any(dim=1).sum().item()
        total += labels.size(0)
    return {
        "top1": 100.0 * correct1 / total,
        "top5": 100.0 * correct5 / total,
        "loss": loss_sum / total,
        "n": total,
    }


def model_size_mb(model):
    # fp32 weights + buffers (batchnorm stats), what the model costs on disk without optimizer state
    n_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    return n_bytes / 2**20


def git_hash():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def append_result(row):
    # append-only log; write the header only when the file is new
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    is_new = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None,
                        help="path to a .pt file; omit to evaluate imagenet weights with an untrained head")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--variant", default="fp32_pytorch")
    parser.add_argument("--notes", default="")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-log", action="store_true", help="don't append to experiments.csv")
    args = parser.parse_args()

    # seed so the randomly initialised head is the same every run
    torch.manual_seed(0)
    device = get_device()

    model = build_model(pretrained=args.checkpoint is None)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint)
    model.to(device)

    dataset = get_datasets()[args.split]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    metrics = evaluate(model, loader, device)
    size_mb = model_size_mb(model)

    print(f"checkpoint: {args.checkpoint or 'none (imagenet backbone, random head)'}")
    print(f"split: {args.split} ({metrics['n']} images), device: {device}")
    print(f"top1: {metrics['top1']:.2f}%  top5: {metrics['top5']:.2f}%  loss: {metrics['loss']:.4f}")
    print(f"size: {size_mb:.2f} MB")

    if not args.no_log:
        notes = f"split={args.split}"
        if args.checkpoint:
            notes += f" ckpt={args.checkpoint}"
        if args.notes:
            notes += f" {args.notes}"
        append_result({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "git_hash": git_hash(),
            "variant": args.variant,
            "size_mb": f"{size_mb:.2f}",
            "top1": f"{metrics['top1']:.2f}",
            "top5": f"{metrics['top5']:.2f}",
            "device": "M2 MacBook Pro",
            "compute_unit": device.type,
            "notes": notes,
        })
        print(f"appended row to {RESULTS_CSV}")


if __name__ == "__main__":
    main()
