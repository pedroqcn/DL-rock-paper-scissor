# Evaluate a trained checkpoint on the clean and shifted test images, run with :
#    python -m eval.evaluate \
#            --split data/split.csv \
#            --image-root data/hagrid \
#            --checkpoint checkpoints/baseline.pt \
#            --model cnn.model:GestureCNN \
#            --out results/baseline

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo.predictor import CLASS_NAMES, build_model, load_model_class, pick_device  
from eval.conditions import CONDITIONS, apply_condition  
from eval.metrics import participant_bootstrap_ci, plot_confusion_matrix, summarize  #

INPUT_SIZE = 128
PAD_FRAC = 0.25  #TODO: replace crop_hand() with the shared preprocessing once merged


def crop_hand(image, box_norm, pad_frac=PAD_FRAC, size=INPUT_SIZE):
    # Padded square crop around the hand, resized to size x size, just a place holder
    # for the shared prepocessing and should swap when the real one is here
    W, H = image.size
    x, y, bw, bh = box_norm
    bx0, by0, bx1, by1 = x * W, y * H, (x + bw) * W, (y + bh) * H
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    side = max(bx1 - bx0, by1 - by0) * (1 + 2 * pad_frac)
    left, top = cx - side / 2, cy - side / 2
    crop = image.crop((int(round(left)), int(round(top)),
                       int(round(left + side)), int(round(top + side))))  # out-of-bounds -> black
    crop = crop.resize((size, size), Image.BILINEAR)
    scale = size / side
    hand_box = ((bx0 - left) * scale, (by0 - top) * scale, (bx1 - left) * scale, (by1 - top) * scale)
    return np.asarray(crop, dtype=np.float32) / 255.0, hand_box


def load_checkpoint(path, model_spec, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    names = [c.lower() for c in ckpt.get("class_names", CLASS_NAMES)]
    if names != CLASS_NAMES:
        raise ValueError(f"checkpoint class_names {names} != shared order {CLASS_NAMES}")
    model = build_model(load_model_class(model_spec), len(names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)
    return model, mean, std


def load_test_rows(split_csv):
    df = pd.read_csv(split_csv)
    needed = {"image_path", "participant_id", "label", "split", "x", "y", "width", "height"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"split.csv is missing columns: {sorted(missing)}")
    test = df[df["split"] == "test"].reset_index(drop=True)
    if test.empty:
        raise ValueError("no rows with split == 'test'")
    return test


def build_condition_batches(test, image_root):
    crops, boxes = [], []
    for row in test.itertuples():
        with Image.open(os.path.join(image_root, row.image_path)) as im:
            crop, box = crop_hand(im.convert("RGB"), (row.x, row.y, row.width, row.height))
        crops.append(crop)
        boxes.append(box)
    batches = {}
    for cond in CONDITIONS:
        batches[cond] = np.stack([apply_condition(c, cond, i, b)
                                  for i, (c, b) in enumerate(zip(crops, boxes))])
    return batches


@torch.no_grad()
def predict(model, images, mean, std, device, batch_size=128):
    preds = []
    for start in range(0, len(images), batch_size):
        x = (images[start:start + batch_size] - mean) / std
        x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
        preds.append(model(x).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def save_examples(batches, path, k=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = list(batches)
    fig, axes = plt.subplots(len(conds), k, figsize=(1.6 * k, 1.7 * len(conds)))
    for r, cond in enumerate(conds):
        for c in range(k):
            ax = axes[r, c]
            if c < len(batches[cond]):
                ax.imshow(np.clip(batches[cond][c], 0, 1))
            ax.axis("off")
        axes[r, 0].set_title(cond, fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/split.csv")
    ap.add_argument("--image-root", required=True, help="extracted HaGRID root; image_path is relative to it")
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--name", action="append", help="label per checkpoint (default: file name)")
    ap.add_argument("--model", required=True, help="model class as 'module:ClassName'")
    ap.add_argument("--out", default="results")
    ap.add_argument("--bootstrap", type=int, default=1000, help="participant resamples for the CI (0 = off)")
    args = ap.parse_args()

    names = args.name or [os.path.splitext(os.path.basename(p))[0] for p in args.checkpoint]
    if len(names) != len(args.checkpoint):
        raise SystemExit("give one --name per --checkpoint")
    os.makedirs(args.out, exist_ok=True)
    device = pick_device()

    test = load_test_rows(args.split)
    print(f"{len(test)} test images from {test['participant_id'].nunique()} participants; "
          f"class counts {test['label'].value_counts().sort_index().to_dict()}")
    batches = build_condition_batches(test, args.image_root)
    save_examples(batches, os.path.join(args.out, "examples_conditions.png"))

    rows, pred_rows = [], []
    for ckpt_path, name in zip(args.checkpoint, names):
        model, mean, std = load_checkpoint(ckpt_path, args.model, device)
        for cond, images in batches.items():
            y_pred = predict(model, images, mean, std, device)
            y_true = test["label"].to_numpy()
            s = summarize(y_true, y_pred)
            row = {"model": name, "condition": cond}
            row.update({k: v for k, v in s.items() if k != "confusion_matrix"})
            if args.bootstrap:
                row["macro_f1_ci_low"], row["macro_f1_ci_high"] = participant_bootstrap_ci(
                    y_true, y_pred, test["participant_id"].to_numpy(), n_boot=args.bootstrap)
            rows.append(row)
            plot_confusion_matrix(s["confusion_matrix"], f"{name}: {cond}",
                                  os.path.join(args.out, f"cm_{name}_{cond}.png"))
            pred_rows.append(pd.DataFrame({
                "model": name, "condition": cond, "image_path": test["image_path"],
                "participant_id": test["participant_id"], "label": y_true, "pred": y_pred}))
            print(f"{name:>12} | {cond:<15} macro-F1 {s['macro_f1']:.4f}  acc {s['accuracy']:.4f}")

    results = pd.DataFrame(rows)
    clean = results[results["condition"] == "clean"].set_index("model")["macro_f1"]
    results["drop_vs_clean"] = results.apply(lambda r: clean[r["model"]] - r["macro_f1"], axis=1)
    results.to_csv(os.path.join(args.out, "results.csv"), index=False)
    pd.concat(pred_rows).to_csv(os.path.join(args.out, "predictions.csv"), index=False)
    print(f"\nSaved results to {args.out}/")


if __name__ == "__main__":
    main()
