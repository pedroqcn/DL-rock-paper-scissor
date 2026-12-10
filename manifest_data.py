"""Load clean HaGRID hand crops from the team's participant split."""

import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from model import CLASS_NAMES


def read_splits(manifest, root):
    samples = {"train": [], "val": []}
    people = {}
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        columns = {"participant_id", "split", "image_path", "label", "x", "y", "width", "height"}
        missing = columns.difference(rows.fieldnames or ())
        if missing:
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")
        for row in rows:
            person, split = row["participant_id"].strip(), row["split"].strip()
            if not person or split not in ("train", "val", "test"):
                raise ValueError(f"Invalid participant or split on CSV line {rows.line_num}.")
            if people.setdefault(person, split) != split:
                raise ValueError(f"Participant {person} occurs in multiple splits.")
            if split == "test":
                continue
            label = int(row["label"])
            box = tuple(float(row[k]) for k in ("x", "y", "width", "height"))
            x, y, w, h = box
            if not (0 <= label < len(CLASS_NAMES) and 0 <= x < 1 and 0 <= y < 1
                    and 0 < w <= 1 and 0 < h <= 1 and x + w <= 1.000001 and y + h <= 1.000001):
                raise ValueError(f"Invalid label or normalized hand box on CSV line {rows.line_num}.")
            samples[split].append((root / row["image_path"], label, box))
    for split, records in samples.items():
        if {label for _, label, _ in records} != set(range(len(CLASS_NAMES))):
            raise ValueError(f"The {split} split must contain all three gestures.")
    return samples


def augment_crop(crop, hand, rng):
    crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.5, 1.3))
    crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.7, 1.3))
    left, top, right, bottom = hand
    width, height = crop.size
    regions = [(0, 0, left, height), (right, 0, width, height),
               (0, 0, width, top), (0, bottom, width, height)]
    regions = [r for r in regions if r[2] - r[0] >= 3 and r[3] - r[1] >= 3]
    if regions:
        x0, y0, x1, y1 = rng.choice(regions)
        w = rng.randint(3, min(24, x1 - x0))
        h = rng.randint(3, min(24, y1 - y0))
        x, y = rng.randint(x0, x1 - w), rng.randint(y0, y1 - h)
        crop.paste(tuple(rng.randrange(256) for _ in range(3)), (x, y, x + w, y + h))
    return crop


class HandCrops(Dataset):
    def __init__(self, samples, padding, stats=None, augmentation_rng=None):
        self.samples = samples
        self.padding = padding
        self.stats = stats
        self.augmentation_rng = augmentation_rng

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, (x, y, w, h) = self.samples[index]
        with Image.open(path) as source:
            width, height = source.size
            side = math.ceil(max(w * width, h * height) * (1 + 2 * self.padding))
            # Shift the square inward when possible. PIL pads any remaining overhang.
            left = round((x + w / 2) * width - side / 2)
            top = round((y + h / 2) * height - side / 2)
            left = min(max(left, min(0, width - side)), max(0, width - side))
            top = min(max(top, min(0, height - side)), max(0, height - side))
            crop = source.convert("RGB").crop((left, top, left + side, top + side))
            crop = crop.resize((128, 128), Image.Resampling.BILINEAR)
            if self.augmentation_rng is not None:
                scale = 128 / side
                hand = (max(0, math.floor((x * width - left) * scale)),
                        max(0, math.floor((y * height - top) * scale)),
                        min(128, math.ceil(((x + w) * width - left) * scale)),
                        min(128, math.ceil(((y + h) * height - top) * scale)))
                crop = augment_crop(crop, hand, self.augmentation_rng)
            image = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255
        if self.stats is not None:
            mean, std = self.stats
            image = (image - mean) / std
        return image, label


def baseline_loaders(manifest: Path, root: Path, seed: int, padding: float, *, augmented=False):
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("Crop padding must be finite and nonnegative.")
    samples = read_splits(manifest, root)
    clean_crops = HandCrops(samples["train"], padding)
    total = torch.zeros(3, dtype=torch.float64)
    squares = torch.zeros_like(total)
    pixels = 0
    for images, _ in DataLoader(clean_crops, batch_size=64):
        images = images.double()
        total += images.sum(dim=(0, 2, 3))
        squares += images.square().sum(dim=(0, 2, 3))
        pixels += images.numel() // 3
    mean = total / pixels
    std = (squares / pixels - mean.square()).clamp_min(0).sqrt()
    if (std == 0).any():
        raise ValueError("A training RGB channel has zero variance.")
    stats = mean.float()[:, None, None], std.float()[:, None, None]
    augmentation_rng = random.Random(seed) if augmented else None
    train = DataLoader(HandCrops(samples["train"], padding, stats, augmentation_rng), batch_size=64,
                       shuffle=True, generator=torch.Generator().manual_seed(seed))
    val = DataLoader(HandCrops(samples["val"], padding, stats), batch_size=64)
    return train, val, mean.float().tolist(), std.float().tolist()
