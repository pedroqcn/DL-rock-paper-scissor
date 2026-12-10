# Testing rig for the eval pipeline with fake data
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

OUT = "smoke_output"


class TinyCNN(nn.Module):

    def __init__(self, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(8, num_classes))

    def forward(self, x):
        return self.net(x)


def main():
    rng = np.random.default_rng(0)
    img_dir = os.path.join(OUT, "images")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for i in range(36):
        h, w = 384, 512
        img = (rng.uniform(0.3, 0.8, (h, w, 3)) * 255).astype(np.uint8)
        x, y, bw, bh = rng.uniform(0.2, 0.5), rng.uniform(0.2, 0.5), 0.2, 0.3
        img[int(y * h):int((y + bh) * h), int(x * w):int((x + bw) * w)] = (230, 190, 160)
        name = f"img_{i:03d}.jpg"
        Image.fromarray(img).save(os.path.join(img_dir, name))
        rows.append({"image_path": name, "participant_id": f"p{i % 9}", "label": i % 3,
                     "split": "test" if i % 9 < 3 else "train", "x": x, "y": y,
                     "width": bw, "height": bh})
    split_csv = os.path.join(OUT, "split.csv")
    pd.DataFrame(rows).to_csv(split_csv, index=False)

    ckpt_path = os.path.join(OUT, "fake_checkpoint.pt")
    torch.save({"model_state_dict": TinyCNN().state_dict(),
                "class_names": ["rock", "paper", "scissors"],
                "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}, ckpt_path)

    cmd = [sys.executable, "-m", "eval.evaluate", "--split", split_csv, "--image-root", img_dir,
           "--checkpoint", ckpt_path, "--name", "smoke", "--model", "eval.smoke_test:TinyCNN",
           "--out", os.path.join(OUT, "results"), "--bootstrap", "200"]
    subprocess.run(cmd, check=True)
    print("\nSmoke test passed. Outputs are in smoke_output/results/.")


if __name__ == "__main__":
    main()
