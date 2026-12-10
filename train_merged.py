"""Train a spatial classifier on frozen HaGRID features from both datasets."""

import argparse
import csv
import hashlib
import io
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from manifest_data import HandCrops, read_splits
from model import CLASS_NAMES, SpatialGestureCNN

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
BASELINE = PROJECT / "runs/local-baseline-42-20261208-005137-799576/best.pt"
MANIFEST = DATA / "split-local-42.csv"
HAGRID_ROOT = DATA / "hagrid-sample-30k-384p"
KAGGLE_ZIP = DATA / "dataset2.zip"


def kaggle_crops(stats, kaggle_zip=KAGGLE_ZIP):
    images, labels, seen = [], [], {}
    with ZipFile(kaggle_zip) as archive:
        for name in sorted(archive.namelist()):
            path = Path(name)
            if path.suffix.lower() != ".png" or path.parent.name not in CLASS_NAMES:
                continue
            label = CLASS_NAMES.index(path.parent.name)
            raw = archive.read(name)
            digest = hashlib.sha256(raw).digest()
            if digest in seen:
                if label != seen[digest]:
                    raise ValueError(f"Conflicting labels for {name}")
                continue
            seen[digest] = label
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert("RGB")
            # Frame the hand against this dataset's green screen.
            r, g, b = np.asarray(image, dtype=np.int16).transpose(2, 0, 1)
            ys, xs = np.where((r > g + 3) & (r > b + 8))
            if len(xs) > 100:
                x0, x1 = np.percentile(xs, [0.5, 99.5])
                y0, y1 = np.percentile(ys, [0.5, 99.5])
                side = round(1.2 * max(x1 - x0, y1 - y0))
                left, top = round((x0 + x1 - side) / 2), round((y0 + y1 - side) / 2)
                image = image.crop((left, top, left + side, top + side))
            image = image.resize((128, 128), Image.Resampling.BILINEAR)
            rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
            images.append((rgb - stats[0]) / stats[1])
            labels.append(label)
            if len(images) == 32:
                yield torch.stack(images), torch.tensor(labels)
                images, labels = [], []
    if images:
        yield torch.stack(images), torch.tensor(labels)


@torch.no_grad()
def features(model, batches, flip, device):
    vectors, targets = [], []
    for images, labels in batches:
        images = images.to(device)
        for view in ([images, images.flip(-1)] if flip else [images]):
            vectors.append(model.pool(model.features(view)).cpu())
            targets.append(labels)
    return torch.cat(vectors), torch.cat(targets)


def run(baseline=BASELINE, manifest=MANIFEST, hagrid_root=HAGRID_ROOT, kaggle_zip=KAGGLE_ZIP, run_name=None):
    baseline = Path(baseline).resolve()
    torch.manual_seed(42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    saved = torch.load(baseline, map_location="cpu", weights_only=True)
    model = SpatialGestureCNN().to(device)
    weights = {k.removeprefix("features."): v for k, v in saved["model_state_dict"].items()
               if k.startswith("features.")}
    model.features.load_state_dict(weights)
    model.eval()
    samples = read_splits(Path(manifest), Path(hagrid_root))
    stats = tuple(torch.tensor(saved[k])[:, None, None] for k in ("mean", "std"))

    def hagrid(split):
        crops = HandCrops(samples[split], saved["crop_padding"], stats)
        return DataLoader(crops, batch_size=32)

    print(f"Extracting HaGRID training features on {device}", flush=True)
    hx, hy = features(model, hagrid("train"), True, device)
    print("Extracting Kaggle training features", flush=True)
    kx, ky = features(model, kaggle_crops(stats, kaggle_zip), True, device)
    vx, vy = features(model, hagrid("val"), False, device)
    train = TensorDataset(torch.cat([hx, kx]), torch.cat([hy, ky]))
    batches = DataLoader(train, batch_size=128, shuffle=True)
    vx = vx.to(device)
    counts = {"hagrid_train": len(hy) // 2, "kaggle_train": len(ky) // 2, "hagrid_val": len(vy)}
    print(counts, flush=True)
    run_dir = PROJECT / "runs" / (run_name or datetime.now().strftime("merged-spatial-42-%Y%m%d-%H%M%S-%f"))
    run_dir.mkdir(parents=True)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=0.0005)
    loss_fn = nn.CrossEntropyLoss()
    best, best_epoch = -1, 0
    with (run_dir / "history.csv").open("w", newline="") as history:
        writer = csv.writer(history)
        writer.writerow(("epoch", "train_loss", "val_accuracy", "val_macro_f1"))
        for epoch in range(1, 41):
            model.classifier.train()
            total = 0
            for vectors, labels in batches:
                optimizer.zero_grad()
                loss = loss_fn(model.classifier(vectors.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()
                total += loss.item() * len(labels)
            model.eval()
            with torch.no_grad():
                pred = model.classifier(vx).argmax(1).cpu()
            cm = torch.bincount(3 * vy + pred, minlength=9).reshape(3, 3)
            accuracy = cm.diag().sum().item() / len(vy)
            f1 = (2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean().item()
            writer.writerow((epoch, total / len(train), accuracy, f1))
            history.flush()
            print(f"Epoch {epoch:02d}  val accuracy {accuracy:.4f}  macro-F1 {f1:.4f}", flush=True)
            if f1 > best:
                best, best_epoch = f1, epoch
                checkpoint = dict(saved, model_state_dict=model.state_dict(), architecture="SpatialGestureCNN",
                                  condition="merged-spatial", epoch=epoch, val_macro_f1=f1,
                                  val_accuracy=accuracy, base_checkpoint=str(baseline.relative_to(PROJECT)),
                                  manifest=str(Path(manifest)), counts=counts)
                torch.save(checkpoint, run_dir / "pending.pt")
                (run_dir / "pending.pt").replace(run_dir / "best.pt")
            if epoch - best_epoch >= 8:
                break
    print(f"Best epoch {best_epoch}: {run_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE, help="baseline best.pt to take conv weights from")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="split CSV (e.g. splits/split.csv)")
    parser.add_argument("--data-root", type=Path, default=HAGRID_ROOT, help="extracted hagrid-sample-30k-384p folder")
    parser.add_argument("--kaggle-zip", type=Path, default=KAGGLE_ZIP, help="Kaggle rock-paper-scissors zip")
    parser.add_argument("--run-name", help="folder name under runs/ (default: timestamped)")
    args = parser.parse_args()
    run(args.baseline, args.manifest, args.data_root, args.kaggle_zip, args.run_name)
