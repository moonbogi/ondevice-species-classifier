import os

import matplotlib
matplotlib.use("Agg")  # no display needed, just write the png
import matplotlib.pyplot as plt
import torch

from train.dataset import IMAGENET_MEAN, IMAGENET_STD, get_datasets, read_class_names

ROOT = "data/CUB_200_2011"


def main():
    torch.manual_seed(0)  # makes the random crops/flips in the grid repeatable
    datasets = get_datasets(ROOT)
    class_names = read_class_names(ROOT)

    for name, ds in datasets.items():
        labels = {label for _, label in ds.samples}
        print(f"{name}: {len(ds)} images, {len(labels)} classes")
    print("class names:", len(class_names))

    train_paths = {p for p, _ in datasets["train"].samples}
    val_paths = {p for p, _ in datasets["val"].samples}
    test_paths = {p for p, _ in datasets["test"].samples}
    print("overlap train/val:", len(train_paths & val_paths))
    print("overlap train/test:", len(train_paths & test_paths))
    print("overlap val/test:", len(val_paths & test_paths))

    image, label = datasets["train"][0]
    print("sample tensor:", tuple(image.shape), image.dtype, "label", label)

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        image, label = datasets["train"][i * 300]  # spread across classes
        image = (image * std + mean).clamp(0, 1)  # undo normalization for display
        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.set_title(class_names[label], fontsize=8)
        ax.axis("off")
    fig.tight_layout()

    os.makedirs("logs", exist_ok=True)
    fig.savefig("logs/sample_batch.png", dpi=100)
    print("saved logs/sample_batch.png")


if __name__ == "__main__":
    main()
