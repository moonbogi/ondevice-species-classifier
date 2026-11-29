import argparse
import os

import coremltools as ct
import numpy as np
import torch
from PIL import Image

from train.dataset import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from train.model import build_model, load_checkpoint

OUT_DIR = "checkpoints/coreml"


class NormalizedModel(torch.nn.Module):
    # takes rgb in [0, 1] and applies imagenet normalization inside the model.
    # core ml's ImageType can only scale by one number plus a per-channel bias,
    # it can't divide by a per-channel std, so the std has to live in the graph.
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def load_wrapped_model(checkpoint):
    model = build_model(pretrained=False)
    load_checkpoint(model, checkpoint)
    return NormalizedModel(model).eval()


def convert_fp16(wrapped):
    example = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    # jit.trace is coremltools' most tested torch path; the model has no
    # data-dependent control flow, so tracing captures it fully
    traced = torch.jit.trace(wrapped, example)

    return ct.convert(
        traced,
        # pixels come in as 0..255, scale=1/255 maps them to the [0, 1] the wrapper expects
        inputs=[ct.ImageType(name="image", shape=example.shape, scale=1 / 255.0,
                             color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="logits")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )


def package_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return total / 2**20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/full/best.pt")
    args = parser.parse_args()

    wrapped = load_wrapped_model(args.checkpoint)
    mlmodel = convert_fp16(wrapped)
    mlmodel.short_description = "EfficientNet-B0 fine-tuned on CUB-200-2011, fp16"

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "fp16.mlpackage")
    mlmodel.save(out_path)
    print(f"saved {out_path} ({package_size_mb(out_path):.2f} MB)")

    # quick check on one random image that core ml and pytorch agree; the full
    # parity check on the test split is convert/evaluate_coreml.py
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    coreml_logits = mlmodel.predict({"image": Image.fromarray(pixels)})["logits"]
    with torch.no_grad():
        x = torch.from_numpy(pixels).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        torch_logits = wrapped(x).numpy()
    print("max abs logit diff on one image:", float(np.abs(coreml_logits - torch_logits).max()))
    print("same argmax:", int(coreml_logits.argmax()) == int(torch_logits.argmax()))


if __name__ == "__main__":
    main()
