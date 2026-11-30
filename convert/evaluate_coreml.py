import argparse
import os
from datetime import datetime

import coremltools as ct
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from convert.export import load_wrapped_model, package_size_mb
from train.dataset import eval_resize_crop, load_splits
from train.evaluate import append_result, git_hash

COMPUTE_UNITS = {
    "all": ct.ComputeUnit.ALL,
    "cpu": ct.ComputeUnit.CPU_ONLY,
    "cpu_gpu": ct.ComputeUnit.CPU_AND_GPU,
    "cpu_ne": ct.ComputeUnit.CPU_AND_NE,
}


def load_image(path, resize_crop):
    # same steps as the pytorch eval transform, minus ToTensor/normalize,
    # which the core ml model does itself
    return resize_crop(Image.open(path).convert("RGB"))


def evaluate_coreml(mlmodel, samples, resize_crop):
    correct1 = correct5 = 0
    for path, label in tqdm(samples, desc="coreml eval", leave=False):
        logits = mlmodel.predict({"image": load_image(path, resize_crop)})["logits"].reshape(-1)
        top5 = np.argsort(-logits)[:5]
        correct1 += int(top5[0] == label)
        correct5 += int(label in top5)
    n = len(samples)
    return {"top1": 100.0 * correct1 / n, "top5": 100.0 * correct5 / n, "n": n}


def logit_diff(mlmodel, checkpoint, samples, resize_crop):
    # compare against the fp32 pytorch model on cpu, fed the exact same cropped image
    wrapped = load_wrapped_model(checkpoint)
    diffs, argmax_match = [], 0
    for path, _ in samples:
        image = load_image(path, resize_crop)
        coreml_logits = mlmodel.predict({"image": image})["logits"].reshape(-1)
        with torch.no_grad():
            torch_logits = wrapped(to_tensor(image).unsqueeze(0)).numpy().reshape(-1)
        diffs.append(np.abs(coreml_logits - torch_logits).max())
        argmax_match += int(coreml_logits.argmax() == torch_logits.argmax())
    return float(max(diffs)), float(np.mean(diffs)), argmax_match


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="checkpoints/coreml/fp16.mlpackage")
    parser.add_argument("--variant", default=None, help="defaults to the package name, e.g. fp16")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--compute-unit", choices=sorted(COMPUTE_UNITS), default="all")
    parser.add_argument("--checkpoint", default="checkpoints/full/best.pt",
                        help="pytorch checkpoint to compare logits against")
    parser.add_argument("--diff-images", type=int, default=100)
    parser.add_argument("--notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    variant = args.variant or os.path.basename(args.model).replace(".mlpackage", "")
    mlmodel = ct.models.MLModel(args.model, compute_units=COMPUTE_UNITS[args.compute_unit])
    samples = load_splits("data/CUB_200_2011")[args.split]
    resize_crop = eval_resize_crop()

    metrics = evaluate_coreml(mlmodel, samples, resize_crop)
    size_mb = package_size_mb(args.model)
    print(f"model: {args.model} ({size_mb:.2f} MB), compute unit: {args.compute_unit}")
    print(f"split: {args.split} ({metrics['n']} images)")
    print(f"top1: {metrics['top1']:.2f}%  top5: {metrics['top5']:.2f}%")

    notes = f"split={args.split}"
    if args.diff_images > 0:
        # first n images of the split, so every variant is compared on the same ones
        max_diff, mean_diff, match = logit_diff(mlmodel, args.checkpoint, samples[:args.diff_images], resize_crop)
        print(f"logit diff vs fp32 pytorch on {args.diff_images} images: "
              f"max {max_diff:.4f}, mean of per-image max {mean_diff:.4f}, "
              f"same argmax {match}/{args.diff_images}")
        notes += f" max_logit_diff={max_diff:.4f}"
    if args.notes:
        notes += f" {args.notes}"

    if not args.no_log:
        append_result({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "git_hash": git_hash(),
            "variant": variant,
            "size_mb": f"{size_mb:.2f}",
            "top1": f"{metrics['top1']:.2f}",
            "top5": f"{metrics['top5']:.2f}",
            "device": "M2 MacBook Pro",
            "compute_unit": args.compute_unit,
            "notes": notes,
        })
        print("appended row to results/experiments.csv")


if __name__ == "__main__":
    main()
