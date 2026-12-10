
# Frozen test conditions like clean, dim lighting, background clutter (the clutter patches are placed only outside the hand box)
import numpy as np

BASE_SEED = 4343  # fixed before looking at any test results

CONDITIONS = {
    "clean": {"kind": "clean"},
    "dim_mild": {"kind": "dim", "brightness": 0.55, "gamma": 1.2},
    "dim_severe": {"kind": "dim", "brightness": 0.30, "gamma": 1.5},
    "clutter_mild": {"kind": "clutter", "patches": 4, "min_frac": 0.10, "max_frac": 0.22},
    "clutter_severe": {"kind": "clutter", "patches": 9, "min_frac": 0.12, "max_frac": 0.30},
}


def _rng(condition, index):
    cond_id = list(CONDITIONS).index(condition)
    return np.random.default_rng([BASE_SEED, cond_id, int(index)])


def dim(img, brightness, gamma):
    return np.clip((img ** gamma) * brightness, 0.0, 1.0)


def _overlaps(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def clutter(img, hand_box, rng, patches, min_frac, max_frac, max_tries=200):
    
    out = img.copy()
    h, w = out.shape[:2]
    hb = tuple(float(v) for v in hand_box)
    placed, tries = 0, 0
    while placed < patches and tries < max_tries:
        tries += 1
        pw = int(rng.uniform(min_frac, max_frac) * w)
        ph = int(rng.uniform(min_frac, max_frac) * h)
        px = int(rng.integers(0, max(1, w - pw)))
        py = int(rng.integers(0, max(1, h - ph)))
        if _overlaps((px, py, px + pw, py + ph), hb):
            continue
        out[py:py + ph, px:px + pw] = rng.uniform(0.0, 1.0, size=3).astype(out.dtype)
        placed += 1
    return out


def apply_condition(img, condition, index, hand_box=None):
    spec = CONDITIONS[condition]
    if spec["kind"] == "clean":
        return img
    if spec["kind"] == "dim":
        return dim(img, spec["brightness"], spec["gamma"]).astype(np.float32)
    if spec["kind"] == "clutter":
        if hand_box is None:
            raise ValueError("clutter needs the hand box in crop coordinates")
        return clutter(img, hand_box, _rng(condition, index), spec["patches"],
                       spec["min_frac"], spec["max_frac"]).astype(np.float32)
    raise ValueError(f"unknown condition {condition}")
