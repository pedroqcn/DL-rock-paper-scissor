"""Prepare the fixed HaGRID participant split independently of training."""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image


PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data" / "hagrid-sample-30k-384p"
MANIFEST = PROJECT / "data" / "split-local-42.csv"
GESTURES = ("fist", "palm", "peace")
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
CLASS_NAMES = ("rock", "paper", "scissors")


def choose_samples(rng):
    groups = defaultdict(list)
    for label, gesture in enumerate(GESTURES):
        annotations = json.loads((DATA / "ann_train_val" / f"{gesture}.json").read_text())
        paths = sorted((DATA / "hagrid_30k" / f"train_val_{gesture}").glob("*.jpg"))
        rng.shuffle(paths)
        kept = 0
        for path in paths:
            record = annotations.get(path.stem, {})
            labels = record.get("labels", [])
            boxes = record.get("bboxes", [])
            person = record.get("user_id")
            if not person or len(labels) != len(boxes) or labels.count(gesture) != 1:
                continue
            if any(other in GESTURES and other != gesture for other in labels):
                continue
            box = boxes[labels.index(gesture)]
            if len(box) != 4:
                continue
            x, y, w, h = box
            if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1
                    and x + w <= 1.000001 and y + h <= 1.000001):
                continue
            try:
                with Image.open(path) as image:
                    image.load()
            except OSError:
                continue
            groups[person].append((path.relative_to(DATA).as_posix(), label, box))
            kept += 1
            if kept == 1500:
                break
        print(f"Selected {kept} usable {CLASS_NAMES[label]} images.", flush=True)
        if kept < 3:
            raise ValueError(f"Too few usable images in train_val_{gesture}.")
    return groups


def split_rows(groups, rng):
    totals = Counter(label for samples in groups.values() for _, label, _ in samples)
    counts = {split: Counter() for split in FRACTIONS}
    people = list(groups)
    rng.shuffle(people)
    people.sort(key=lambda person: len(groups[person]), reverse=True)
    rows = []
    for person in people:
        samples = groups[person]
        additions = Counter(label for _, label, _ in samples)

        def imbalance_change(split):
            change = 0.0
            for label, n in additions.items():
                target = FRACTIONS[split] * totals[label]
                before = counts[split][label] - target
                change += ((before + n) ** 2 - before ** 2) / target
            return change

        split = min(FRACTIONS, key=imbalance_change)
        counts[split].update(additions)
        rows.extend((path, person, label, split, *box) for path, label, box in samples)
    for split, per_class in counts.items():
        if len(per_class) != len(GESTURES):
            raise ValueError(f"The {split} split is missing a gesture.")
        summary = ", ".join(f"{per_class[i]} {name}" for i, name in enumerate(CLASS_NAMES))
        print(f"{split}: {summary}", flush=True)
    return rows


def prepare_split():
    if MANIFEST.is_file():
        print(f"Reusing {MANIFEST.name}.", flush=True)
        return
    print("Building the participant split from the local HaGRID images...", flush=True)
    rng = random.Random(SEED)
    rows = split_rows(choose_samples(rng), rng)
    with NamedTemporaryFile(mode="w", newline="", dir=MANIFEST.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            writer = csv.writer(handle)
            writer.writerow(("image_path", "participant_id", "label", "split", "x", "y", "width", "height"))
            writer.writerows(rows)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(MANIFEST)


if __name__ == "__main__":
    prepare_split()
