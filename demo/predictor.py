import importlib
import random
import time

import cv2
import numpy as np
import torch

CLASS_NAMES = ["rock", "paper", "scissors"]  # shared class order: fist=0, palm=1, peace=2
INPUT_SIZE = 128


def load_model_class(spec):
    module_name, class_name = spec.split(":")
    return getattr(importlib.import_module(module_name), class_name)


def build_model(model_cls, num_classes=3):
    try:
        return model_cls(num_classes=num_classes)
    except TypeError:
        return model_cls()

# webcam crop
def preprocess_bgr_crop(crop_bgr, mean, std, size=INPUT_SIZE):

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).contiguous()
    return x

# for testing/running without the model
class StubPredictor:

    class_names = CLASS_NAMES

    def predict(self, crop_bgr):
        start = time.perf_counter()
        probs = np.random.dirichlet(np.ones(3))
        label = int(np.argmax(probs))
        return label, probs, (time.perf_counter() - start) * 1000.0


class CheckpointPredictor:
    def __init__(self, checkpoint_path, model_spec, device=None):
        self.device = torch.device(device) if device else pick_device()
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.class_names = list(ckpt.get("class_names", CLASS_NAMES))
        if [c.lower() for c in self.class_names] != CLASS_NAMES:
            print(f"warning: checkpoint class_names {self.class_names} differ from {CLASS_NAMES}")
        self.mean = [float(v) for v in ckpt["mean"]]
        self.std = [float(v) for v in ckpt["std"]]
        self.model = build_model(load_model_class(model_spec), len(self.class_names))
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, crop_bgr):
        start = time.perf_counter()
        x = preprocess_bgr_crop(crop_bgr, self.mean, self.std).to(self.device)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        label = int(np.argmax(probs))
        latency_ms = (time.perf_counter() - start) * 1000.0
        return label, probs, latency_ms


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def random_move(rng=random):
    return rng.randrange(3)
