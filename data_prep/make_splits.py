"""Build the train/val/test split manifest for the rock-paper-scissors CNN.

Sources
-------
* HaGRID Sample 30K 384p (cj-mills on Hugging Face): fist -> rock, palm -> paper,
  peace -> scissors. Split 70/15/15 by participant (user_id), so every image of a
  person lands in exactly one split. HaGRID's own ``rock`` class (the "horns" sign)
  is NOT used.
* Kaggle drgfreeman/rockpaperscissors: 2,188 green-screen images with no person
  IDs. All of them go to TRAIN only, because near-copies in val/test would leak.

Outputs (in --out, default ``splits/``)
---------------------------------------
* manifest.csv   one row per kept image: path, source, gesture, split, box, ...
* summary.csv    images and participants per gesture and split
* excluded.csv   every dropped HaGRID image with the reason
* config.json    seed, fractions, caps and input fingerprints for reproducibility

Usage
-----
    python data_prep/make_splits.py \
        --hagrid data/raw/hagrid --kaggle data/raw/kaggle_rps --out splits
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image

HAGRID_TO_GESTURE = {"fist": "rock", "palm": "paper", "peace": "scissors"}
GESTURES = ("rock", "paper", "scissors")
SPLITS = ("train", "val", "test")
KAGGLE_DIRS = {"rock": "rock", "paper": "paper", "scissors": "scissors"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

MIN_BOX_PX = 16  # boxes smaller than this on either side are treated as invalid
BOX_TOL = 0.01  # allowed overshoot past the image edge in normalized units


@dataclass
class Record:
    path: str  # relative to the repo root (or absolute if outside it)
    source: str  # "hagrid" or "kaggle"
    gesture: str  # rock / paper / scissors
    orig_label: str
    participant_id: str
    img_w: int
    img_h: int
    # normalized [x_topleft, y_topleft, w, h]; empty for Kaggle (no annotation)
    box: list[float] = field(default_factory=list)
    sha1: str = ""
    split: str = ""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_image_size(path: Path) -> tuple[int, int] | None:
    """Return (w, h) if the file decodes fully, else None."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.size
    except Exception:
        return None


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def box_is_valid(box, w: int, h: int) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    x, y, bw, bh = (float(v) for v in box)
    if bw <= 0 or bh <= 0:
        return False
    if x < -BOX_TOL or y < -BOX_TOL or x + bw > 1 + BOX_TOL or y + bh > 1 + BOX_TOL:
        return False
    return bw * w >= MIN_BOX_PX and bh * h >= MIN_BOX_PX


# --------------------------------------------------------------------------- #
# HaGRID
# --------------------------------------------------------------------------- #
def find_annotation_files(hagrid_root: Path) -> list[Path]:
    """HaGRID ships one JSON per class ({image_id: {bboxes, labels, user_id, ...}})."""
    files = sorted(p for p in hagrid_root.rglob("*.json") if p.stem in HAGRID_TO_GESTURE)
    return files


def index_images(hagrid_root: Path) -> dict[str, Path]:
    """Map image id (file stem) -> path, for the three classes we use."""
    out: dict[str, Path] = {}
    for p in hagrid_root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS and any(
            part in HAGRID_TO_GESTURE or part.endswith(tuple(f"_{c}" for c in HAGRID_TO_GESTURE))
            for part in p.parts
        ):
            out[p.stem] = p
    return out


def load_hagrid(hagrid_root: Path, repo_root: Path) -> tuple[list[Record], list[dict]]:
    ann_files = find_annotation_files(hagrid_root)
    if not ann_files:
        sys.exit(f"No HaGRID annotation JSON for {sorted(HAGRID_TO_GESTURE)} under {hagrid_root}")
    images = index_images(hagrid_root)

    kept: list[Record] = []
    excluded: list[dict] = []
    seen: set[str] = set()
    for ann_file in ann_files:
        cls = ann_file.stem
        with open(ann_file) as f:
            anns = json.load(f)
        # The sample ships the FULL HaGRID annotation files (~28k ids per class) but
        # only ~1.75k images per class, so keep just the ids whose image is present.
        present = {k: v for k, v in anns.items() if k in images}
        print(f"  {cls}: {len(present)} images present of {len(anns)} annotated ids")
        for image_id, ann in present.items():
            if image_id in seen:  # same image listed under two classes -> ambiguous
                excluded.append({"image_id": image_id, "class": cls, "reason": "listed_in_two_classes"})
                continue
            seen.add(image_id)

            def drop(reason: str) -> None:
                excluded.append({"image_id": image_id, "class": cls, "reason": reason})

            path = images[image_id]
            labels = list(ann.get("labels", []))
            bboxes = list(ann.get("bboxes", []))
            user_id = ann.get("user_id")
            if not user_id:
                drop("no_user_id")
                continue
            if len(labels) != len(bboxes):
                drop("labels_bboxes_mismatch")
                continue
            targets = {lab for lab in labels if lab in HAGRID_TO_GESTURE}
            if len(targets) > 1:
                drop("conflicting_target_gestures")
                continue
            if targets != {cls}:
                drop("class_label_not_in_annotation")
                continue
            target_boxes = [b for b, lab in zip(bboxes, labels) if lab == cls]
            if len(target_boxes) != 1:
                drop("multiple_target_hands")
                continue
            size = read_image_size(path)
            if size is None:
                drop("unreadable_image")
                continue
            w, h = size
            box = [float(v) for v in target_boxes[0]]
            if not box_is_valid(box, w, h):
                drop("invalid_box")
                continue
            kept.append(
                Record(
                    path=rel(path, repo_root),
                    source="hagrid",
                    gesture=HAGRID_TO_GESTURE[cls],
                    orig_label=cls,
                    participant_id=str(user_id),
                    img_w=w,
                    img_h=h,
                    box=[round(v, 6) for v in box],
                    sha1=file_sha1(path),
                )
            )
    return kept, excluded


# --------------------------------------------------------------------------- #
# Participant-level split
# --------------------------------------------------------------------------- #
def assign_participants(records: list[Record], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Greedy group split: each participant goes to the split whose per-gesture
    counts are furthest below target, so classes stay close to 70/15/15."""
    per_person: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        per_person[r.participant_id][r.gesture] += 1

    totals = Counter(r.gesture for r in records)
    target = {s: {g: fractions[s] * totals[g] for g in GESTURES} for s in SPLITS}
    current = {s: Counter() for s in SPLITS}

    people = list(per_person)
    rng = random.Random(seed)
    rng.shuffle(people)  # random tie-break, then largest groups first
    people.sort(key=lambda p: -sum(per_person[p].values()))

    assignment: dict[str, str] = {}
    for p in people:
        counts = per_person[p]

        def cost(split: str) -> float:
            # squared relative overfill across all splits if p joins `split`
            total = 0.0
            for s in SPLITS:
                for g in GESTURES:
                    c = current[s][g] + (counts[g] if s == split else 0)
                    t = max(target[s][g], 1e-9)
                    total += ((c - t) / t) ** 2 * fractions[s]
            return total

        best = min(SPLITS, key=cost)
        assignment[p] = best
        current[best].update(counts)
    return assignment


def cap_per_class(records: list[Record], cap: int, fractions: dict[str, float], seed: int) -> list[Record]:
    """Downsample each (split, gesture) cell to cap * fraction, keeping splits by person."""
    rng = random.Random(seed)
    out: list[Record] = []
    for s in SPLITS:
        limit = round(cap * fractions[s])
        for g in GESTURES:
            cell = sorted((r for r in records if r.split == s and r.gesture == g), key=lambda r: r.path)
            rng.shuffle(cell)
            out.extend(cell[:limit])
    return out


# --------------------------------------------------------------------------- #
# Kaggle (train only)
# --------------------------------------------------------------------------- #
def load_kaggle(kaggle_root: Path, repo_root: Path) -> tuple[list[Record], list[dict]]:
    kept: list[Record] = []
    excluded: list[dict] = []
    for gesture, sub in KAGGLE_DIRS.items():
        # The Kaggle zip holds two identical copies (top level and rps-cv-images/);
        # prefer the top-level folder and never read both.
        folder = kaggle_root / sub
        if not folder.is_dir():
            folders = sorted(p for p in kaggle_root.rglob(sub) if p.is_dir())
            if not folders:
                sys.exit(f"Kaggle folder '{sub}/' not found under {kaggle_root}")
            folder = folders[0]
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            size = read_image_size(path)
            if size is None:
                excluded.append({"image_id": path.stem, "class": f"kaggle_{sub}", "reason": "unreadable_image"})
                continue
            kept.append(
                Record(
                    path=rel(path, repo_root),
                    source="kaggle",
                    gesture=gesture,
                    orig_label=sub,
                    participant_id="kaggle_unknown",
                    img_w=size[0],
                    img_h=size[1],
                    sha1=file_sha1(path),
                    split="train",
                )
            )
    return kept, excluded


# --------------------------------------------------------------------------- #
# Checks and outputs
# --------------------------------------------------------------------------- #
def check_no_leakage(records: list[Record]) -> None:
    by_person: dict[str, set[str]] = defaultdict(set)
    by_hash: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r.source == "hagrid":
            by_person[r.participant_id].add(r.split)
        by_hash[r.sha1].add(r.split)
    person_leaks = [p for p, s in by_person.items() if len(s) > 1]
    hash_leaks = [h for h, s in by_hash.items() if len(s) > 1]
    paths = Counter(r.path for r in records)
    dup_paths = [p for p, c in paths.items() if c > 1]
    kaggle_outside_train = [r.path for r in records if r.source == "kaggle" and r.split != "train"]
    problems = []
    if person_leaks:
        problems.append(f"{len(person_leaks)} participants appear in more than one split")
    if hash_leaks:
        problems.append(f"{len(hash_leaks)} identical image files appear in more than one split")
    if dup_paths:
        problems.append(f"{len(dup_paths)} paths are listed twice")
    if kaggle_outside_train:
        problems.append(f"{len(kaggle_outside_train)} Kaggle images outside train")
    if problems:
        sys.exit("LEAKAGE CHECK FAILED: " + "; ".join(problems))
    print("Leakage check passed: no participant, file hash or path is shared across splits.")


def write_outputs(records, excluded, out_dir: Path, config: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = sorted(records, key=lambda r: (SPLITS.index(r.split), r.source, r.gesture, r.path))

    with open(out_dir / "manifest.csv", "w", newline="") as f:
        cols = ["path", "split", "source", "gesture", "orig_label", "participant_id",
                "img_w", "img_h", "box_x", "box_y", "box_w", "box_h", "sha1"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            d = asdict(r)
            box = d.pop("box") or ["", "", "", ""]
            d.update(dict(zip(["box_x", "box_y", "box_w", "box_h"], box)))
            w.writerow({k: d[k] for k in cols})

    rows = []
    for s in SPLITS:
        for src in ("hagrid", "kaggle", "all"):
            for g in (*GESTURES, "all"):
                sel = [r for r in records if r.split == s
                       and (src == "all" or r.source == src) and (g == "all" or r.gesture == g)]
                if not sel and src == "kaggle":
                    continue
                people = {r.participant_id for r in sel if r.source == "hagrid"}
                rows.append({"split": s, "source": src, "gesture": g,
                             "images": len(sel), "hagrid_participants": len(people)})
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    with open(out_dir / "excluded.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "class", "reason"])
        w.writeheader()
        w.writerows(sorted(excluded, key=lambda e: (e["class"], e["reason"], e["image_id"])))

    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    # Same HaGRID rows in the format train.py / manifest_data.py / eval.evaluate read:
    # image_path is relative to the extracted hagrid-sample-30k-384p folder, label is the
    # class index (rock 0, paper 1, scissors 2). Kaggle rows have no hand box, so the
    # training scripts load them separately from dataset2.zip.
    hagrid_root = "hagrid-sample-30k-384p/"
    with open(out_dir / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "participant_id", "label", "split", "x", "y", "width", "height"])
        for r in records:
            if r.source != "hagrid":
                continue
            image_path = r.path.split(hagrid_root, 1)[1]
            w.writerow([image_path, r.participant_id, GESTURES.index(r.gesture), r.split, *r.box])

    # console table
    print(f"\n{'split':<6} {'source':<7} {'rock':>6} {'paper':>6} {'scis.':>6} {'all':>6} {'people':>7}")
    for row in rows:
        if row["gesture"] != "all":
            continue
        cells = {r["gesture"]: r["images"] for r in rows
                 if r["split"] == row["split"] and r["source"] == row["source"]}
        print(f"{row['split']:<6} {row['source']:<7} {cells.get('rock', 0):>6} {cells.get('paper', 0):>6} "
              f"{cells.get('scissors', 0):>6} {row['images']:>6} {row['hagrid_participants']:>7}")
    reasons = Counter(e["reason"] for e in excluded)
    print(f"\nExcluded {len(excluded)} images: " + ", ".join(f"{k}={v}" for k, v in reasons.most_common()))
    print(f"Wrote {out_dir}/manifest.csv, split.csv, summary.csv, excluded.csv, config.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hagrid", type=Path, default=Path("data/raw/hagrid"))
    ap.add_argument("--kaggle", type=Path, default=Path("data/raw/kaggle_rps"),
                    help="folder holding rock/ paper/ scissors/ (train-only); pass --no-kaggle to skip")
    ap.add_argument("--no-kaggle", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("splits"))
    ap.add_argument("--seed", type=int, default=4343)
    ap.add_argument("--cap", type=int, default=1500, help="max HaGRID images per gesture (all splits)")
    ap.add_argument("--fractions", type=float, nargs=3, default=(0.70, 0.15, 0.15),
                    metavar=("TRAIN", "VAL", "TEST"))
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    fractions = dict(zip(SPLITS, args.fractions))
    if abs(sum(fractions.values()) - 1) > 1e-6:
        sys.exit("--fractions must sum to 1")

    hagrid, excluded = load_hagrid(args.hagrid, repo_root)
    print(f"HaGRID: {len(hagrid)} usable images from "
          f"{len({r.participant_id for r in hagrid})} participants")

    assignment = assign_participants(hagrid, fractions, args.seed)
    for r in hagrid:
        r.split = assignment[r.participant_id]
    hagrid = cap_per_class(hagrid, args.cap, fractions, args.seed)

    kaggle: list[Record] = []
    if not args.no_kaggle:
        kaggle, kaggle_excluded = load_kaggle(args.kaggle, repo_root)
        excluded += kaggle_excluded
        print(f"Kaggle: {len(kaggle)} images, all assigned to train")

    records = hagrid + kaggle
    check_no_leakage(records)

    config = {
        "seed": args.seed,
        "fractions": fractions,
        "hagrid_cap_per_gesture": args.cap,
        "hagrid_label_map": HAGRID_TO_GESTURE,
        "kaggle_policy": "train_only" if kaggle else "not_used",
        "min_box_px": MIN_BOX_PX,
        "box_format": "normalized [x_topleft, y_topleft, w, h]; empty for kaggle",
        "manifest_sha1_of_paths": hashlib.sha1(
            "\n".join(sorted(r.path for r in records)).encode()).hexdigest(),
    }
    write_outputs(records, excluded, args.out, config)


if __name__ == "__main__":
    main()
