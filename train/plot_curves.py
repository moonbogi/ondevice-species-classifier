import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", default="logs/train_full_history.csv")
    parser.add_argument("--out", default="results/baseline_curves.png")
    args = parser.parse_args()

    df = pd.read_csv(args.history)
    epochs = df["epoch"] + 1  # history is 0-indexed, the log prints from 1
    best = df["val_top1"].idxmax()

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4.2))

    # val is dashed so the two lines differ by more than colour
    ax_loss.plot(epochs, df["train_loss"], color=TRAIN_COLOR, lw=2, label="train")
    ax_loss.plot(epochs, df["val_loss"], color=VAL_COLOR, lw=2, ls="--", label="val")
    ax_loss.set_title("Loss (label-smoothed cross-entropy)", loc="left")
    ax_loss.set_ylabel("loss")

    ax_acc.plot(epochs, df["train_top1"], color=TRAIN_COLOR, lw=2, label="train (augmented crops)")
    ax_acc.plot(epochs, df["val_top1"], color=VAL_COLOR, lw=2, ls="--", label="val")
    ax_acc.scatter(epochs[best], df["val_top1"][best], s=40, color=VAL_COLOR, zorder=3,
                   edgecolor="white", linewidth=1.5)
    ax_acc.annotate(f"best val {df['val_top1'][best]:.2f}% (epoch {epochs[best]})",
                    (epochs[best], df["val_top1"][best]), xytext=(-10, -28),
                    textcoords="offset points", ha="right", fontsize=9, color="#333333")
    ax_acc.set_title("Top-1 accuracy", loc="left")
    ax_acc.set_ylabel("top-1 (%)")

    for ax in (ax_loss, ax_acc):
        ax.set_xlabel("epoch")
        ax.grid(True, color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)

    fig.suptitle("EfficientNet-B0 on CUB-200-2011, fp32 baseline", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
