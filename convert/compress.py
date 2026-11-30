import argparse
import os
import random

import coremltools as ct
import coremltools.optimize.coreml as cto
from PIL import Image

from convert.export import OUT_DIR, package_size_mb
from train.dataset import eval_resize_crop, load_splits

FP16_PATH = os.path.join(OUT_DIR, "fp16.mlpackage")

# every config leaves weight_threshold at its default of 2048: tensors smaller
# than that (biases, small depthwise kernels) stay fp16. that's 359 of 427
# tensors but only ~1% of the parameters, and they're also the most sensitive.


def int8_weights(model):
    # one scale per output channel, symmetric around zero (no zero point)
    config = cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel"))
    return cto.linear_quantize_weights(model, config)


def palettize(model, nbits):
    # k-means clusters each weight tensor into 2**nbits values, stores a lookup
    # table plus an nbits index per weight. per_tensor = one table per tensor
    config = cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(
        mode="kmeans", nbits=nbits, granularity="per_tensor"))
    return cto.palettize_weights(model, config)


def palette_6bit(model):
    return palettize(model, 6)


def palette_4bit(model):
    return palettize(model, 4)


def prune_50_fp16(model):
    # zero the 50% smallest-magnitude weights in each tensor (unstructured),
    # stored as a sparse fp16 tensor with a bitmask
    config = cto.OptimizationConfig(global_config=cto.OpMagnitudePrunerConfig(target_sparsity=0.5))
    return cto.prune_weights(model, config)


def calibration_images(n=200, seed=0):
    # from the train split only, with the same resize/crop as eval, since that's
    # the distribution the activations will see at inference time
    train = load_splits("data/CUB_200_2011")["train"]
    samples = random.Random(seed).sample(train, n)
    resize_crop = eval_resize_crop()
    return [{"image": resize_crop(Image.open(path).convert("RGB"))} for path, _ in samples]


def w8a8(model):
    # step 1: calibrate activation ranges on sample images and insert int8
    # quantize/dequantize ops on activations
    act_config = cto.OptimizationConfig(global_config=cto.experimental.OpActivationLinearQuantizerConfig(
        mode="linear_symmetric"))
    model = cto.linear_quantize_activations(model, act_config, calibration_images())
    # step 2: int8 weights, same as int8_weights
    return int8_weights(model)


VARIANTS = {
    "int8_weights": int8_weights,
    "palette_6bit": palette_6bit,
    "palette_4bit": palette_4bit,
    "prune_50_fp16": prune_50_fp16,
    "w8a8": w8a8,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS) + ["all"], required=True)
    args = parser.parse_args()

    names = sorted(VARIANTS) if args.variant == "all" else [args.variant]
    for name in names:
        # reload each time so no variant starts from another's output
        model = ct.models.MLModel(FP16_PATH)
        compressed = VARIANTS[name](model)
        out_path = os.path.join(OUT_DIR, f"{name}.mlpackage")
        compressed.save(out_path)
        print(f"{name}: saved {out_path} ({package_size_mb(out_path):.2f} MB)")


if __name__ == "__main__":
    main()
