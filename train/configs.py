# named training configs, picked with `python -m train.train --config <name>`

BASE = {
    "epochs": 30,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 0.05,
    "warmup_epochs": 2,
    "label_smoothing": 0.1,
    "num_workers": 4,
    "seed": 0,
}

CONFIGS = {
    # one epoch to check the loop runs end to end and to time an epoch
    "smoke": {**BASE, "epochs": 1, "warmup_epochs": 0},
    # fp32 baseline run
    "full": BASE,
}


def get_config(name):
    if name not in CONFIGS:
        raise ValueError(f"unknown config {name!r}, choose from {sorted(CONFIGS)}")
    return dict(CONFIGS[name], name=name)
