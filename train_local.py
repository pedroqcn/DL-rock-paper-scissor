"""Train locally using the combined HaGRID and Kaggle data."""

from datetime import datetime
from pathlib import Path

import torch

from manifest_data import baseline_loaders
from train import train_baseline


PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data" / "hagrid-sample-30k-384p"
MANIFEST = PROJECT / "data" / "split-local-42.csv"
SEED = 42
PADDING = 0.10


def run_training(*, augmented=False, seed=SEED):
    condition = "augmented" if augmented else "baseline"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Computing training-set RGB statistics, then training {condition} on {device}...", flush=True)
    training, validation, mean, std = baseline_loaders(MANIFEST, DATA, seed, PADDING, augmented=augmented)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = PROJECT / "runs" / f"local-{condition}-{seed}-{timestamp}"
    checkpoint = train_baseline(training, validation, run, mean=mean, std=std,
                                seed=seed, device=device, crop_padding=PADDING, condition=condition)
    print(f"Best checkpoint: {checkpoint}", flush=True)


if __name__ == "__main__":
    from train_merged import run

    run()
