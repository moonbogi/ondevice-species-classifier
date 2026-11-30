import os
import random
from collections import defaultdict

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def read_id_file(path):
    # every CUB metadata file is "<image_id> <value>" per line
    out = {}
    with open(path) as f:
        for line in f:
            image_id, value = line.strip().split(" ", 1)
            out[int(image_id)] = value
    return out


def read_class_names(root):
    names = read_id_file(os.path.join(root, "classes.txt"))
    # "001.Black_footed_Albatross" -> "Black_footed_Albatross", indexed from 0
    return [names[i].split(".", 1)[1] for i in sorted(names)]


def load_splits(root, val_fraction=0.1, seed=0):
    paths = read_id_file(os.path.join(root, "images.txt"))
    labels = read_id_file(os.path.join(root, "image_class_labels.txt"))
    is_train = read_id_file(os.path.join(root, "train_test_split.txt"))

    train_by_class = defaultdict(list)
    test = []
    for image_id in sorted(paths):
        path = os.path.join(root, "images", paths[image_id])
        label = int(labels[image_id]) - 1  # classes are 1..200 in the files
        if is_train[image_id] == "1":
            train_by_class[label].append((path, label))
        else:
            test.append((path, label))

    # stratified: take the same fraction from each class so val covers all 200
    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(train_by_class):
        samples = train_by_class[label]
        rng.shuffle(samples)
        n_val = max(1, round(len(samples) * val_fraction))
        val.extend(samples[:n_val])
        train.extend(samples[n_val:])

    return {"train": train, "val": val, "test": test}


def build_transform(train):
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        eval_resize_crop(),
        transforms.ToTensor(),
        normalize,
    ])


def eval_resize_crop():
    # shared by pytorch eval and core ml eval so both see the exact same pixels.
    # 256 -> 224 is the usual imagenet eval ratio (crop keeps 87.5%)
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
    ])


class CUBDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        # a few CUB images are grayscale, so force 3 channels
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def get_datasets(root="data/CUB_200_2011", val_fraction=0.1, seed=0):
    splits = load_splits(root, val_fraction, seed)
    return {
        "train": CUBDataset(splits["train"], build_transform(train=True)),
        "val": CUBDataset(splits["val"], build_transform(train=False)),
        "test": CUBDataset(splits["test"], build_transform(train=False)),
    }
