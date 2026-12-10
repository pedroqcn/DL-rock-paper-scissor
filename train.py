"""Train the baseline CNN using normalized RGB crops."""

import argparse
import csv
from collections.abc import Iterable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import CLASS_NAMES, GestureCNN

Batch = tuple[torch.Tensor, torch.Tensor]


def train_epoch(model, batches, loss_fn, optimizer, device):
    model.train()
    loss_sum, examples = 0.0, 0
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        flip_mask = torch.rand(len(labels), 1, 1, 1, device=device) < 0.5
        images = torch.where(flip_mask, images.flip(-1), images)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        examples += len(labels)
    if not examples:
        raise ValueError("The training split has no examples.")
    return loss_sum / examples


@torch.inference_mode()
def validate_epoch(model, batches, loss_fn, device):
    model.eval()
    loss_sum, examples = 0.0, 0
    classes = len(CLASS_NAMES)
    confusion = torch.zeros((classes, classes), dtype=torch.int64)
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += loss_fn(logits, labels).item() * len(labels)
        examples += len(labels)
        indices = (labels * classes + logits.argmax(dim=1)).cpu()
        confusion += torch.bincount(indices, minlength=classes**2).reshape(classes, classes)
    if not examples:
        raise ValueError("The validation split has no examples.")
    totals = confusion.sum(dim=0) + confusion.sum(dim=1)
    macro_f1 = (2 * confusion.diag() / totals.clamp_min(1)).mean().item()
    return loss_sum / examples, macro_f1


def train_baseline(
    train_batches: Iterable[Batch],
    val_batches: Iterable[Batch],
    run_dir: Path,
    *,
    mean: Sequence[float],
    std: Sequence[float],
    device: str | torch.device = "cpu",
    seed: int = 42,
    epochs: int = 25,
    crop_padding: float | None = None,
    condition: str = "baseline",
) -> Path:
    """Train from reusable batch loaders and return the best checkpoint path."""
    if not 1 <= epochs <= 25:
        raise ValueError("The baseline needs between 1 and 25 epochs.")
    torch.manual_seed(seed)
    model = GestureCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    loss_fn = nn.CrossEntropyLoss()
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = run_dir / "best.pt"
    best_macro_f1, best_epoch = -1.0, 0

    with (run_dir / "history.csv").open("w", newline="") as history:
        writer = csv.writer(history)
        writer.writerow(("epoch", "train_loss", "val_loss", "val_macro_f1"))
        for epoch in range(1, epochs + 1):
            train_loss = train_epoch(model, train_batches, loss_fn, optimizer, device)
            val_loss, macro_f1 = validate_epoch(model, val_batches, loss_fn, device)
            writer.writerow((epoch, train_loss, val_loss, macro_f1))
            history.flush()
            print(
                f"Epoch {epoch:02d}  train loss {train_loss:.4f}  "
                f"val loss {val_loss:.4f}  val macro-F1 {macro_f1:.4f}",
                flush=True,
            )
            if macro_f1 > best_macro_f1:
                best_macro_f1, best_epoch = macro_f1, epoch
                pending_checkpoint = run_dir / "best.pt.tmp"
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "condition": condition,
                        "class_names": CLASS_NAMES,
                        "mean": list(mean),
                        "std": list(std),
                        "crop_padding": crop_padding,
                        "seed": seed,
                        "epoch": epoch,
                        "val_macro_f1": macro_f1,
                    },
                    pending_checkpoint,
                )
                pending_checkpoint.replace(checkpoint)
            if epoch - best_epoch >= 5:
                print(f"Early stopping. Best validation macro-F1 was at epoch {best_epoch}.")
                break
    return checkpoint


def smoke_test():
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(0)
    images = (torch.rand(12, 3, 128, 128, generator=generator) - 0.5) / 0.25
    labels = torch.arange(len(images)) % len(CLASS_NAMES)
    training = DataLoader(TensorDataset(images[:6], labels[:6]), batch_size=3, shuffle=True)
    validation = DataLoader(TensorDataset(images[6:], labels[6:]), batch_size=3)

    with TemporaryDirectory() as directory:
        checkpoint = train_baseline(
            training, validation, Path(directory) / "smoke",
            mean=[0.5] * 3, std=[0.25] * 3, epochs=2,
        )
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        restored = GestureCNN()
        restored.load_state_dict(saved["model_state_dict"])
        with torch.inference_mode():
            logits = restored.eval()(images[:1])
        if logits.shape != (1, len(CLASS_NAMES)) or not torch.isfinite(logits).all():
            raise RuntimeError("The reloaded checkpoint produced invalid logits.")
    print("Smoke test passed. The baseline ran and its checkpoint reloaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Train and reload on synthetic data.")
    mode.add_argument("--manifest", type=Path, help="Train on the team's split CSV.")
    parser.add_argument("--data-root", type=Path, default=Path("data/hagrid-sample-30k-384p"))
    parser.add_argument("--run-dir", type=Path, help="New directory for the checkpoint and history.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, choices=range(1, 26), default=25)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, mps, or cuda.")
    parser.add_argument("--crop-padding", type=float, default=0.10,
                        help="Extra space per side as a fraction of the longer hand-box edge.")
    args = parser.parse_args()
    if args.smoke:
        smoke_test()
    elif args.manifest:
        if not args.manifest.is_file():
            parser.error(f"Split CSV not found: {args.manifest}")
        run_dir = args.run_dir or Path("runs") / f"baseline-{args.seed}"
        if run_dir.exists():
            parser.error(f"Choose a new run directory: {run_dir} already exists.")
        from manifest_data import baseline_loaders

        training, validation, mean, std = baseline_loaders(
            args.manifest, args.data_root, args.seed, args.crop_padding
        )
        checkpoint = train_baseline(
            training, validation, run_dir, mean=mean, std=std, seed=args.seed,
            epochs=args.epochs, device=args.device, crop_padding=args.crop_padding,
        )
        print(f"Best baseline checkpoint: {checkpoint}")
    else:
        parser.print_help()
