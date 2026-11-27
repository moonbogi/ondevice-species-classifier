import timm
import torch

NUM_CLASSES = 200


def build_model(pretrained=True):
    # imagenet backbone, timm swaps the 1000-class head for a fresh 200-class one
    return timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=NUM_CLASSES)


def load_checkpoint(model, path):
    ckpt = torch.load(path, map_location="cpu")
    # train.py saves {"model": state_dict, ...}; also accept a bare state_dict
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    return ckpt
